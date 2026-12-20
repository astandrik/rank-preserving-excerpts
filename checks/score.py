"""Compute a public exhaustive multivector baseline, then save local query-conditioned top-10 maps."""
import sys, json, struct, time, hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from grid import *
D=BASE.parent/'results'
def main():
    seed=time.monotonic()
    qlist={i:q for i,q,_,_ in iterate("queries")}
    labels=qrels()
    assert set(qlist)==set(range(494))==set(labels)
    off=np.cumsum([0]+[len(qlist[i]) for i in range(len(qlist))])
    Q=np.concatenate([qlist[i] for i in range(len(qlist))]).astype(np.float64)
    scores=np.full((len(qlist),500),np.nan)
    full=np.full_like(scores,np.nan)
    sentinel=0
    seen=set()
    for doc,d,(h,w),_ in iterate("corpus"):
        assert doc not in seen and d.shape==(h*w+11,128)
        seen.add(doc)
        raw=Q @ d.astype(np.float64).T
        allmax=raw.max(axis=1)
        scores[:,doc]=np.add.reduceat(allmax.astype(np.float32).astype(np.float64),off[:-1])
        full[:,doc]=np.add.reduceat(allmax,off[:-1])
        sentinel+=np.count_nonzero(allmax<0)
        if len(seen) in (5,50,250,500): print(len(seen),round(time.monotonic()-seed,3),flush=True)
    assert len(seen)==500 and np.isfinite(scores).all()
    assert set.union(*labels.values())<=seen
    np.save(BASE/'unmasked.npy',scores,allow_pickle=False)
    top=np.argsort(-scores,axis=1,kind='stable')
    ref=np.argsort(-full,axis=1,kind='stable')
    nq=len(top)
    stats=dict(nq=nq,pages=len(seen),queries_vectors=len(Q),total_rels=sum(map(len,labels.values())),negative_row_max=int(sentinel),
      top11_changes=int(np.count_nonzero((top[:,:11]!=ref[:,:11]).any(axis=1))),
      largest_score_change=float(np.max(np.abs(scores-full))),
      ties10=int(sum(scores[i,a[9]]==scores[i,a[10]]for i,a in enumerate(top))))
    for k in (1,5,10):
        hits=[len(set(line[:k])&labels[i]) for i,line in enumerate(top)]
        stats[f'macro_recall{k}']=float(np.mean([x/len(labels[i]) for i,x in enumerate(hits)]))
        stats[f'hits{k}']=sum(bool(x)for x in hits)
    print('reference',stats)
    T=1<<48
    def fixed(x):
        scaled=np.asarray(x,dtype=np.float64)*T
        assert np.isfinite(scaled).all() and abs(scaled).max()<2**58 and np.equal(scaled,np.rint(scaled)).all(),(scaled.flatten()[np.where((scaled!=np.rint(scaled)).flatten())[0][0]],'inexact')
        return scaled.astype(np.int64)
    persist=0;cases=0;cnt=0
    out=BASE/'top.bin'
    meta=[]
    with out.open('wb') as f:
        f.write(b'MATRIX01'+struct.pack('<II',nq*10,48))
        for doc,d,(h,w),_ in iterate('corpus'):
            target=np.argwhere(top[:,:10]==doc)
            if not len(target):continue
            v=np.concatenate([qlist[q]for q,_ in target])
            A=(v.astype(np.float64)@d.astype(np.float64).T).astype(np.float32)
            start=0
            for q,j in target:
                m=len(qlist[q])
                Z=A[start:start+m]
                start+=m
                permanent=Z[:,[0,1,2,3,-7,-6,-5,-4,-3,-2,-1]].max(axis=1)
                G=Z[:,4:-7].reshape(m,h,w)
                assert G.shape==(m,h,w)
                peak=np.maximum(G.max(axis=(1,2)),permanent)
                persist+=int((peak==permanent).sum());cnt+=m
                expected=int(fixed(scores[q,doc]))
                assert int(fixed(peak).sum())==expected
                # Minimum sufficient precision for all one-rectangle maxima.
                fixed(permanent);fixed(np.maximum(G.max(axis=1),permanent[:,None]));fixed(np.maximum(G.max(axis=2),permanent[:,None]))
                alt=int(top[q,10]); runner=int(top[q,1])
                loss=expected-int(fixed(scores[q,alt]))+(doc<alt)
                loss1=expected-int(fixed(scores[q,runner]))+(doc<runner) if j==0 else 0
                assert loss>0 and (j or loss1>0)
                f.write(struct.pack('<6I3q',q,doc,j,m,h,w,expected,loss,loss1))
                f.write(permanent.astype('<f4').tobytes())
                f.write(G.astype('<f4').tobytes())
                meta.append([int(q),int(doc),int(j),int(alt),int(doc in labels[q]),m,h,w])
                cases+=1
    assert cases==4940
    stats.update(top10_rows=cnt,service_among_row_maxima=persist,cases=cases)
    with out.open('rb') as f: stats['scorefile_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
    (D/'baseline.json').write_text(json.dumps(stats,indent=2)+'\n')
    (BASE/'meta.json').write_text(json.dumps(meta))
    print('all',round(time.monotonic()-seed,3),stats)
if __name__=='__main__':main()
