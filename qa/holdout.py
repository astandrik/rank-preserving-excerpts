"""Direct, single-process CPU comparison. No precomputed proper crop is visible to a search."""
from pathlib import Path
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import certificates as cc
def catalog(data,p):
    q=p['qid'];ids=[];full=[];prices=[];spans=[]
    for d,l,r,rank,charge in p['arms']['full']['positions']:
        ids.append(d)
        u=data['docs'][d]['units']
        assert len(u)==1+r
        price=[charge];cells=[(l,r)]
        for x in range(len(u)):
            for y in range(x,len(u)):
                if x==0 and y==r:continue
                cells.append((x,y))
                price.append(sum(t[3]for t in u[x:y+1]))
        prices.append(price);spans.append(cells)
    return ids,prices,spans
def measure(key,rt,tok,Q,meta,skip,ids,F,price,limits,edge):
    got={};N=0;matter=0
    def source(i,j):
        nonlocal N,matter
        d=ids[i];l,r=limits[i][j]
        a=tok.encode(span(meta['docs'][d],l,r),add_special_tokens=False).ids
        assert len(a)==sum(row[2]for row in meta['docs'][d]['units'][l:r+1])
        N+=len(a)+3;matter+=price[i][j];return a
    def score(i,j,a,x):
        z=remove_skip(a,x,skip)
        s=(Q@z.astype(np.float64).T).max(axis=1).astype(np.float32).astype(np.float64)*2**48
        if not (np.isfinite(s).all() and (np.rint(s)==s).all()):raise ValueError('precision')
        assert (i,j)not in got
        val=int(s.astype(np.int64).sum());got[i,j]=val;return val
    def oracle(i,j):
        a=source(i,j)
        return score(i,j,a,infer(rt,[a],'d',1)[0])
    t=time.perf_counter_ns()
    if key in ('path','uniform','last'):
        dec=cc.online(ids,price,F,edge,oracle,key)
        optimum=dec['value'];solution=dec['chain'];rnd=dec['rounds'];trace=dec['trace']
    else:
        index=[(i,j)for i,v in enumerate(price)for j in range(1,len(v))]
        if key=='batch':
            texts=[source(i,j) for i,j in index]
            out=infer(rt,texts,'d',batch=12)
            for (i,j),a,x in zip(index,texts,out,strict=True):score(i,j,a,x)
            rnd=(len(index)+11)//12
        else:
            for i,j in index:oracle(i,j)
            rnd=len(index)
        val=[[(F[i]if not j else got[i,j],cost,j)for j,cost in enumerate(row)]for i,row in enumerate(price)]
        optimum,_,solution=cc.solve(val,ids,edge,[None]*len(ids));trace=[]
    dt=(time.perf_counter_ns()-t)*1.e-9
    stop=0;cap=sum(row[0]for row in price)*3//5
    for a,b,c in trace:
        if a>cap or b<=cap:break
        stop+=c
    return dict(time=dt,calls=len(got),tokens=N,content=matter,value=optimum,rounds=rnd,cap_calls=stop,solution=list(solution)),got
def run():
    setup()
    rt=encoder('retrieve');tok=token('retrieve')
    stamp=hashlib.sha256((ROOT/'qa/HOLDOUT.md').read_bytes()).hexdigest()
    assert stamp== (ROOT/'qa/holdout.sha256').read_text().split()[0]
    meta=take(O/'ready.json');plans=take(O/'choices.json');skip=set(meta['skip'])
    Q=np.load(O/'queries.npy',allow_pickle=False).astype(np.float64)
    Z=np.load(O/'scores.npy',allow_pickle=False)
    rng=random.Random(659001)
    directory=O/'holdout';directory.mkdir(exist_ok=True)
    now=time.monotonic()
    for _ in range(2):infer(rt,[[5100,2350,1106,2585]*k for k in (10,20,30,40,50,60)],'d')
    combined=[];records=[]
    for n,p in enumerate(plans[1::12]):
        i=p['qid'];assert i==12*n+1
        order=['serial','path','uniform','batch'];rng.shuffle(order)
        dest=directory/f'item{i}.json'
        if not dest.exists():
            ids,prices,boxes=catalog(meta,p)
            edge=(p['edge'][0]//128,p['edge'][1])
            full=[int(Z[i,d])for d in ids]
            receipts=[]
            for epoch in [0,1]:
                temp={}
                for label in (order if epoch==0 else order[::-1]):
                    rec,scores=measure(label,rt,tok,Q[i],meta,skip,ids,full,prices,boxes,edge)
                    temp[label]=(rec,scores)
                checkpoint=temp['serial'][0]['value']
                ref=temp['serial'][1]
                if epoch==0:
                    oracle=dict(i=i,edge=edge,rows=[[d,[[full[h]if not j else ref[h,j],price,*boxes[h][j]] for j,price in enumerate(prices[h])]]for h,d in enumerate(ids)])
                else:
                    assert all(oracle['rows'][h][1][j][0]==s for (h,j),s in ref.items())
                for s,(rec,values)in temp.items():
                    path=rec['solution']
                    keys=[(full[h]if not j else ref[h,j],-ids[h])for h,j in enumerate(path)]+[edge]
                    rec.update(method=s,pass_id=epoch,order_ok=all(u>v for u,v in zip(keys,keys[1:])),
                       same_cost=rec['value']==checkpoint,
                       changed_scores=sum(v!=ref[k]for k,v in values.items()),
                       max_score_error=max((abs(v-ref[k])/2**48 for k,v in values.items()),default=0.))
                    assert rec['value']==sum(prices[h][j]for h,j in enumerate(path))
                    if s!='batch':assert rec['order_ok'] and rec['same_cost'] and not rec['changed_scores']
                    receipts.append(rec)
            raw=dict(oracle=oracle,times=receipts,stamp=stamp)
            part=dest.with_suffix('.incomplete')
            value(part,raw);part.rename(dest)
        rec=take(dest)
        assert rec['stamp']==stamp and rec['oracle']['i']==i
        records.append(rec['oracle'])
        combined.append(dict(i=i,times=rec['times']))
        print(n+1,'/48',round(time.monotonic()-now,2),'s',flush=True)
    assert len(records)==48
    (R/'holdout-oracle.json').write_text(json.dumps(records,separators=(',',':'))+'\n')
    value(R/'holdout-time.json',combined)
    audits=[cc.inspect(t)for t in records]
    (R/'holdout-cert.json').write_text(json.dumps(audits,separators=(',',':'))+'\n')
    print('done',len(combined),round(time.monotonic()-now,2),flush=True)
if __name__=='__main__':run()
