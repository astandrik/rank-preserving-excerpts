"""CPU reader timing, first question per article. No inference results reused inside the timer."""
from pathlib import Path
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from reader import *
def benchmark():
    setup()
    plans=take(O/'choices.json');data=take(O/'ready.json');reference=readcache()
    tokens=token('read');model=encoder('read')
    rng=random.Random(8851)
    root=O/'reader-times';root.mkdir(exist_ok=True)
    modes=['full','minimum','prefix','protect','matched','drop','local']
    def evaluate(i,mode,plan):
        items=plan['positions']
        start=time.perf_counter_ns()
        qs=[prepare(i,d,l,r,data,tokens)for d,l,r,j,c in items]
        ids=sorted(range(len(items)),key=lambda j:len(qs[j][0]))
        ans=[None]*len(items);padded=0
        # Batches of four of similar length, without padding across questions.
        for f in range(0,len(ids),4):
            seq=ids[f:f+4];inputs=[qs[j]for j in seq]
            padded+=max(len(v[0])for v in inputs)*len(inputs)
            for j,a in zip(seq,call(model,inputs),strict=True):ans[j]=a
        best=max(range(len(ans)),key=lambda j:ans[j][0],default=-1)
        elapsed=(time.perf_counter_ns()-start)*1.e-9
        std=[reference[i,d,l,r]for d,l,r,j,c in items]
        actual=max(range(len(ans)),key=lambda j:std[j][0],default=-1)
        drift=best!=actual or (best!=-1 and ans[best][1]!=std[actual][1])
        return dict(mode=mode,time=elapsed,padded=padded,count=len(items),different=int(drift),
            pair_different=sum(a[1]!=b[1]for a,b in zip(ans,std)))
    result=[];start=time.monotonic()
    for offset,task in enumerate(plans[::12]):
        q=task['qid'];assert q==12*offset
        path=root/f'timing{q}.json'
        seq=modes[:];rng.shuffle(seq)
        if not path.exists():
            out=[]
            for rep in (-1,0,1,2):
                order=seq if rep in (-1,0) else seq[::-1]if rep==1 else seq[3:]+seq[:3]
                for k in order:
                    s=evaluate(q,k,task['arms'][k])
                    if rep>=0:out.append(dict(i=q,rep=rep,feasible=task['feasible'],**s))
            draft=path.with_suffix('.new');value(draft,out);draft.rename(path)
        result.extend(take(path))
        print(offset+1,'/48',round(time.monotonic()-start,2),flush=True)
    value(R/'reader-time.json',result)
    print('done',len(result),flush=True)
if __name__=='__main__':benchmark()
