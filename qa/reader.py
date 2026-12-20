"""Extract answers from actual text. No answer labels enter selection or inference."""
import sys,struct
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
def prepare(qi,d,u,v,data,tok):
    q=data["tasks"][qi];x=span(data['docs'][d],u,v)
    t=tok.encode(x,add_special_tokens=False);ids=t.ids
    start=len(q['read_ids'])+2
    pair=[101,*q['read_ids'],102,*ids,102]
    assert len(pair)<=512 and len(ids)>0 and len(ids)==sum(k[3]for k in data['docs'][d]['units'][u:v+1])
    return pair,start,t.offsets,x
def call(model,items):
    n=max(len(z[0])for z in items)
    A=np.zeros((len(items),n),np.int64);M=np.zeros_like(A)
    for i,q in enumerate(items):
        ln=len(q[0]);A[i,:ln]=q[0];M[i,:ln]=1
    a,b=model.run(['start_logits','end_logits'],dict(input_ids=A,attention_mask=M))
    assert np.isfinite(a).all()and np.isfinite(b).all()and a.shape==b.shape==A.shape
    out=[]
    for j,(_,p,pos,text)in enumerate(items):
        n=len(pos);beg=a[j,p:p+n].astype(np.float64);end=b[j,p:p+n].astype(np.float64)
        windows=np.lib.stride_tricks.sliding_window_view(np.pad(end,(0,29),constant_values=-np.inf),30)
        z=beg[:,None]+windows
        start,lenminus=divmod(int(z.argmax()),30)
        val=float(z[start,lenminus]);last=start+lenminus
        x=text[pos[start][0]:pos[last][1]]
        out.append((val,x,start,last))
    return out
def keys(choices,data):
    unique=sorted({(row['qid'],d,l,r)for row in choices for a in row['arms'].values() for d,l,r,*_ in a['positions']})
    def size(t):
        i,d,l,r=t
        return sum(g[3]for g in data['docs'][d]['units'][l:r+1])+len(data["tasks"][i]['read_ids'])+3
    return sorted(unique,key=lambda t:(size(t),t))
def predict():
    setup()
    choices=take(O/'choices.json');data=take(O/'ready.json')
    rd=token('read');model=encoder('read')
    sequence=keys(choices,data)
    assert len(sequence)==take(R/'planned.json')['unique_pairs']
    plan=hashlib.sha256((O/'choices.json').read_bytes()).hexdigest()
    assert plan==take(R/'planned.json')['hash']
    cache=O/('reader-'+plan[:12]+'.jsonl')
    completed=0
    if cache.exists():
        for line in cache.read_text().splitlines():
            obj=json.loads(line)
            assert tuple(obj[:4])==sequence[completed]
            completed+=1
    print('pairs',completed,len(sequence),flush=True)
    batch=8
    assert completed==len(sequence)or completed%batch==0
    start=time.monotonic()
    with cache.open('a')as f:
        for p in range(completed,len(sequence),batch):
            indices=sequence[p:p+batch]
            group=[prepare(*idx,data,rd)for idx in indices]
            result=call(model,group)
            block=[]
            for j,(value_,txt,st,end) in enumerate(result):
                ix=indices[j]
                if p%512==0:
                    one=group[j]
                    assert txt==one[3][one[2][st][0]:one[2][end][1]]
                block.append(json.dumps([*ix,value_,txt,st,end],ensure_ascii=False,allow_nan=False))
            f.write('\n'.join(block)+'\n');f.flush()
            if p%256==0:print('processed',p+len(indices),'/',len(sequence),'input length',len(group[-1][0]),'elapsed',round(time.monotonic()-start,2),flush=True)
    print('complete',len(sequence),round(time.monotonic()-start,3))
def readcache():
    key=take(R/'planned.json')['hash']
    data={}
    for line in (O/('reader-'+key[:12]+'.jsonl')).read_text().splitlines():
        i,d,l,r,z,answer,a,b=json.loads(line)
        assert (i,d,l,r)not in data
        data[i,d,l,r]=(z,answer,a,b)
    assert len(data)==take(R/'planned.json')['unique_pairs']
    return data
def metrics():
    setup();cache=readcache()
    choices=take(O/'choices.json');data=take(O/'ready.json')
    scored=[]
    for rec in choices:
        q=rec['qid'];item=data['tasks'][q]
        for mode,plan in rec['arms'].items():
            allrows=[]
            inputs=0
            for d,l,r,pos,cost in plan['positions']:
                z,answer,a,b=cache[q,d,l,r]
                allrows.append((z,-pos,answer))
                inputs+=cost+len(item['read_ids'])+3
            if allrows:
                z,j,answer=max(allrows);first=allrows[0][-1];j=-j
                em,f=eval_metrics(item['answers'],answer);fe,ff=eval_metrics(item['answers'],first)
            else:em=f=fe=ff=0;j=-1
            scored.append([q,rec['article'],mode,int(rec['feasible']),rec['cap'],plan['total'],inputs,len(allrows),
               int(plan['ordered']),int(plan['covered']),j,em,f,fe,ff])
    import csv
    with (R/'reader.csv').open('w')as file:
        w=csv.writer(file);w.writerow(['i','article','mode','feasible','cap','context','input','count','ordered','span','selected','em','f1','em_first','f1_first']);w.writerows(scored)
if __name__=='__main__':
    if '--metrics'not in sys.argv:predict()
    metrics()
