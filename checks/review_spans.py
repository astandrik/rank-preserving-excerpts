"""Independent score tables, order optimization, evidence-aware ties and prefix controls."""
from pathlib import Path
import sys,csv,struct,json,ctypes as C
import numpy as np
D=Path(__file__).resolve().parents[1];T=D/'tmp';R=D/'results'
lib=C.CDLL(str(T/'intervals.dylib'))
ptr=lambda t:np.ctypeslib.ndpointer(dtype=t,flags=('C_CONTIGUOUS','ALIGNED'))
lib.interval.argtypes=[C.c_int,C.c_int,ptr('float32'),ptr('float32'),ptr('int64')]
lib.interval.restype=C.c_int
def all_scores(s,p):
    m,n=s.shape
    out=np.empty((n,n),np.int64)
    assert lib.interval(n,m,s,p,out)==0
    return out
def rowwise(s,p):
    m,n=s.shape
    out=np.zeros((n,n),np.int64)
    for j in range(n):
        x=np.maximum(np.maximum.accumulate(s[:,j:],axis=1),p[:,None])
        out[j,j:]=(x.astype(np.float64)*2**55).astype(np.int64).sum(axis=0)
    return out
def controls():
    rng=np.random.default_rng(31357)
    for _ in range(500):
        n=int(rng.integers(1,24));m=int(rng.integers(1,8))
        s=rng.integers(-4,5,(m,n)).astype(np.float32)/np.float32(4)
        p=rng.integers(-4,5,m).astype(np.float32)/np.float32(4)
        assert np.array_equal(np.triu(all_scores(s,p)),rowwise(s,p))
def info(tag):
    suffix=json.loads((T/(tag+'alignment.json')).read_text())
    return suffix,{(q,d):[np.array(s)for s in sets]for q,d,sets in suffix['position_sets']if sets}
def readpage(f):
    header=f.read(48);q,d,k,m,h,n,s,*_=struct.unpack('<6I3q',header)
    p=np.fromfile(f,'<f4',m);a=np.fromfile(f,'<f4',m*n).reshape(m,n)
    assert h==1 and k<10 and m==32
    return q,d,k,n,s*128,p,a
def init(z):
    return np.array([z],np.int64),np.zeros(1,dtype=np.int64),np.zeros(1,dtype=np.int64)
def dp(right,values,sz,hit,eq,allowed,mode):
    z,c,h=right
    sub=np.searchsorted(z,values,side='right'if eq else'left')-1
    ids=np.flatnonzero((sub>=0)&allowed)
    assert len(ids)
    cost=c[sub[ids]]+sz[ids]
    if mode=='tie':cost+=10*sz[ids]+(~hit[ids]).astype(int)
    # For this variant, +1 counts all missing including unlabelled items,
    # which is constant across solutions for the same suffix.
    maximum=np.iinfo(np.int64).max
    mins=np.full(cost.max()+1,maximum,np.int64)
    np.minimum.at(mins,cost,values[ids])
    reach=np.flatnonzero(mins<np.minimum.accumulate(np.r_[np.int64(maximum),mins[:-1]]))[::-1]
    cand=values[ids]==mins[cost]
    which=np.full(len(mins),len(values),np.int64)
    np.minimum.at(which,cost[cand],ids[cand])
    k=which[reach]
    return mins[reach],reach,h[sub[k]]+hit[k]
def overlap(groups,l,r,n):
    frac=max(float(np.mean((x>=l)&(x<=r)))for x in groups)
    span=r-l+1
    indices=np.arange(n-span+1)
    rand=np.zeros(len(indices),bool)
    for x in groups:rand|=(indices<=x.min())&(indices+span-1>=x.max())
    return frac,float(rand.mean()),int(span>=min(x.max()-x.min()+1 for x in groups))
def process(tag):
    data,labels=info(tag)
    stem=tag+'crops.csv' if tag else 'text-crops.csv'
    orig=np.genfromtxt(R/stem,names=True,delimiter=',',dtype=np.int64)
    orig.sort(order=['q','rank','sent'])
    orig=orig.reshape(300,10,2)
    pairlist=[];summaries=[];total=0
    with (T/(tag+'text.bin')).open('rb')as f, (T/(tag+'text-crop.dat')).open() as fm:
        assert struct.unpack('<8sII',f.read(16))==(b'MATRIX01',3000,48)
        for q in range(300):
            texts=[readpage(f)for _ in range(10)]
            rows=[list(map(int,next(fm).split()))for _ in range(10)]
            assert all(line[:3]==[q,texts[k][1],k]for k,line in enumerate(rows))
            edge_doc,edge=rows[0][3:5];edge*=128
            slots=['order','tie','gold']
            states=[{k:init(edge)for k in slots}for _ in range(2)]
            history=[[],[]];previous=[[edge]*3 for _ in range(2)]
            for j in reversed(range(10)):
                qi,doc,k,n,s,p,a=texts[j]
                assert qi==q and j==k
                sv=all_scores(a,p)
                assert sv[0,n-1]==s
                total+=n*(n+1)//2
                if q%47==0 and k==0:assert np.array_equal(np.triu(sv),rowwise(a,p))
                groups=labels.get((q,doc),[])
                ref=orig[q,j]
                nxtdoc=texts[j+1][1] if j<9 else edge_doc
                nxtscore=texts[j+1][4] if j<9 else edge
                eq=doc<nxtdoc
                for cut in (0,1):
                    row=ref[cut]
                    assert row['gold']==bool(groups) and row['doc']==doc and row["w"]==n
                    unit=np.asarray(data['bounds'][doc]) if cut else np.arange(n+1)
                    alive=np.nonzero(np.triu(sv[np.ix_(unit[:-1],unit[1:]-1)] >= edge+(doc>edge_doc)))
                    l,r=unit[alive[0]],unit[alive[1]+1]-1
                    values=sv[l,r];sz=r+1-l
                    hit=np.zeros(len(l),dtype=bool)
                    for ids in groups:hit|=(l<=ids.min())&(r>=ids.max())
                    assert row['set_size']==sz.min() and row['same_size']==sz[values==s].min()
                    assert row['set_size']==sz[values>=edge+(doc>edge_doc)].min()
                    if groups:
                        assert row['gold_set_min']==sz[hit].min()
                        assert row['gold_same_min']==sz[hit&(values==s)].min()
                    protected=(values>=nxtscore+int(doc>nxtdoc))
                    eligible=np.flatnonzero(protected)
                    short=eligible[sz[eligible]==sz[eligible].min()]
                    ri=short[values[short].argmax()]
                    for sub in slots:
                        states[cut][sub]=dp(states[cut][sub],values,sz,hit,eq,hit if sub=='gold' and groups else True,sub)
                    best={k:(int(z[1][-1]),int(z[2][-1]))for k,z in states[cut].items()}
                    assert best['order'][0]==best['tie'][0]//11
                    history[cut].append((best,sz[ri],int(hit[ri])))
                    details={'q':q,'doc':doc,'rank':j,'sent':cut,'n':n,'available':int(bool(groups)),'robust_len':int(sz[ri]),'robust_hit':int(hit[ri]),'robust_l':int(l[ri]),'robust_r':int(r[ri])}
                    for vidx,typ in enumerate(('set','order','same')):
                        u,v=int(row[typ+'_l']),int(row[typ+'_r'])
                        val=int(sv[u,v])
                        raw=int((np.maximum(p,np.max(a[:,u:v+1],axis=1)).astype('float64')*2**55).astype('int64').sum())
                        assert val==raw and (val,-doc)>(edge,-edge_doc)
                        if typ!='set':
                            assert (val,-doc)>(previous[cut][vidx],-nxtdoc)
                            previous[cut][vidx]=val
                        if typ=='same':assert val==s
                        details[typ+'_len']=v-u+1;details[typ+'_hit']=int(row[typ+'_hit'])
                        if groups:
                            frac,rnd,fit=overlap(groups,u,v,n)
                            assert bool(row[typ+'_hit'])==(frac==1.)
                            details[typ+'_fraction']=frac;details[typ+'_random']=rnd;details[typ+'_fits']=fit
                    pairlist.append(details)
            for cut in (0,1):
                arr=orig[q,:,cut]
                hist=history[cut][::-1]
                cost,hits=hist[0][0]['order']
                assert cost==arr["order_size"].sum() and hits==arr['order_hit'].sum()
                assert hist[0][0]['gold'][0]==arr['gold_order_size'].sum()
                row=dict(q=q,sent=cut,full=int(arr['w'].sum()),gold=int(arr['gold'].sum()),order=cost,hits=hits,
                    tie_hits=hist[0][0]['tie'][1],oracle=hist[0][0]['gold'][0],
                    robust=int(sum(z[1]for z in hist)),robust_hits=int(sum(z[2]for z in hist)))
                assert row['tie_hits']>=hits and row['robust']>=cost
                for r in [0,1,2,3,5,10]:
                    suffix,h=hist[r][0]['order'] if r<10 else (0,0)
                    for policy in ('whole','same','same_sentence'):
                        head=arr[:r]if policy!='same_sentence'else orig[q,:r,1]
                        extra=int(head['w'if policy=='whole' else 'same_size'].sum())
                        award=int(head['gold'if policy=='whole'else'same_hit'].sum())
                        key=f'{policy}_{r}'
                        row[key]=suffix+extra;row[key+'_hits']=h+award
                summaries.append(row)
            if (q+1)%100==0:print(tag,q+1,total,flush=True)
        assert not f.read(1)
    for kind,source in (('curves',summaries),('proof-coverage',pairlist)):
        with (R/((tag or 'primary-')+kind+'.csv')).open('w') as f:
            out=csv.DictWriter(f,fieldnames=sorted(set().union(*(row.keys()for row in source))))
            out.writeheader();out.writerows(source)
    print('certified',tag,total)
if __name__=='__main__':
    controls()
    for tag in ['','v2-','bge-']:
        if len(sys.argv)==1 or (tag or 'primary')in sys.argv[1:]:process(tag)
