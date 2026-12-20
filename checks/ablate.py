"""Ablation controls. Exclude special document positions from the entire ranking, not just top-10."""
from pathlib import Path
import sys,json,struct,subprocess,csv
import numpy as np
C=Path(__file__).resolve().parent
sys.path.insert(0,str(C))
from visual import items,read_rel,cover
from crop_input import array
from fetch_sci import URL,download
D=C.parent;T=D/'tmp';R=D/'results'
def run(text):
    if text:
        download(URL+'query_token_ids.npy',T/'sci/query_token_ids.npy',38528,'18c58dc54643aea995567aa8df21619ac63b1b52edd286bd3210364ba100c655')
        docs=array('documents');Q=array('queries');keep=~np.isin(array('query_token_ids'),[0,1,101,102,103])
        lens=array('doclens');off=np.cumsum([0]+lens.tolist())
        def corpus(only=None):
            for j,t in enumerate(lens):
                if only is not None and j not in only:continue
                yield j,docs[off[j]:off[j+1]],(1,int(t)-3)
        nq=300;nd=5183;head=2;tail=1
        full=np.load(T/'textwin.npy',mmap_mode='r',allow_pickle=False)[:,:,0,0].T
        alg=json.loads((T/'alignment.json').read_text())
        ann={(i,j):z for i,j,z in alg['gold'] if z}
    else:
        query={q:t for q,t,_ in items('queries')};keys=sorted(query)
        Q=[query[i]for i in keys]
        def corpus(only=None):
            for j,d,xy in items('corpus',only):
                assert xy==(2200,1700)
                yield j,d,(31,24)
        nq=215;nd=1360;head=4;tail=7
        full=(np.load(T/'v3/scores.npy')*2**48).astype(np.int64)
        rel=read_rel(keys)
        ann={k:cover(g,2200,1700,31,24)for k,(grade,g)in rel.items()if grade==2}
    qmat=np.concatenate(Q).astype('float64')
    start=np.cumsum([0]+[len(t)for t in Q])[:-1]
    variants=('noD','noDQ')if text else ('noVisualD',)
    allS={n:np.zeros((nq,nd),np.int64)for n in variants}
    for j,v,shape in corpus():
        score=qmat@v.astype('float64').T
        def maxima(x):
            y=x.max(axis=-1).astype(np.float32).astype(np.float64)*2**48
            assert np.isfinite(y).all() and (np.rint(y)==y).all()
            return y.astype(np.int64)
        assert (np.add.reduceat(maxima(score),start)==full[:,j]).all()
        z=maxima(score[:,head:-tail])
        allS[variants[0]][:,j]=np.add.reduceat(z,start)
        if text:allS['noDQ'][:,j]=np.add.reduceat(z*keep.ravel(),start)
    base=np.argsort(-full,axis=1,kind='stable')
    for name,S in allS.items():
        order=np.argsort(-S,axis=1,kind='stable')
        print(name,'top1 changes',int((base[:,0]!=order[:,0]).sum()),flush=True)
        source=T/(name+'.bin');params=T/(name+'.dat')
        with source.open('wb')as file,params.open('w')as meta:
            file.write(b'MATRIX01'+struct.pack('<II',nq*10,48))
            for d,v,(h,w)in corpus(set(order[:,:10].ravel())):
                for i,j in np.argwhere(order[:,:10]==d):
                    q=Q[i]if name!='noDQ'else Q[i][keep[i]]
                    score=(q.astype(np.float64)@v[head:-tail].astype(np.float64).T).astype(np.float32)
                    assert score.shape==(len(q),h*w) and 1<=len(q)<=128
                    assert score.max(1).astype(np.float64).sum()*2**48==S[i,d]
                    file.write(struct.pack('<6I3q',i,d,j,len(q),h,w,int(S[i,d]),0,0))
                    file.write(np.full(len(q),-2,dtype='<f4').tobytes())
                    file.write(score.astype('<f4').tobytes())
                    anchors=ann.get((i,d),[]);edges=alg['bounds'][d] if text else []
                    alt=order[i,10]
                    print(i,d,j,alt,S[i,alt],len(edges),*edges,len(anchors),*(k for group in anchors for k in group),file=meta)
        target=T/(name+'.csv')
        with target.open('w')as out:
            subprocess.run([str(T/'crops'),str(source),str(params),'text'if text else'image'],stdout=out,check=True)
        v=np.genfromtxt(target,names=True,dtype=np.int64,delimiter=',')
        rt=dict(queries=nq,top1_diff=int((base[:,0]!=order[:,0]).sum()),top10_diff=int((base[:,:10]!=order[:,:10]).any(1).sum()))
        for sent in range(2 if text else 1):
            rows=v[v['sent']==sent]
            rt[str(sent)]=dict(n=int(rows['gold'].sum()),area=int((rows['h']*rows['w']).sum()),
                rank_area=int(rows['order_size'].sum()),set=int(rows['set_hit'].sum()),
                order=int(rows['order_hit'].sum()),exact=int(rows['same_hit'].sum()))
        print(name,rt)
        (R/('ablate-'+name+'.json')).write_text(json.dumps(rt,indent=1)+'\n')
        target.replace(R/('ablate-'+name+'.csv'))
if __name__=='__main__':
    for mode in ('visual','text'):
        if len(sys.argv)==1 or mode in sys.argv[1:]:run(mode=='text')
