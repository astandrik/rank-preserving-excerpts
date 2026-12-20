from pathlib import Path
import sys,csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
from reader import *
def work():
    setup();data=take(O/'ready.json');plans=take(O/'choices.json');control=take(O/'strong.json')
    seen=set(keys(plans,data))
    assert hashlib.sha256((O/'strong.json').read_bytes()).hexdigest()==take(R/'strong-logic.json')['hash']
    ks=[k for k in keys(control,data) if k not in seen]
    path=O/'additional.jsonl'
    n=0
    if path.exists():
        for row in path.read_text().splitlines():
            assert tuple(json.loads(row)[:4])==ks[n]
            n+=1
    print('extra',len(ks),n)
    if n==len(ks):return
    assert n%8==0
    rd=token("read");model=encoder("read")
    with path.open('a')as f:
        for j in range(n,len(ks),8):
            ix=ks[j:j+8];series=call(model,[prepare(*p,data,rd)for p in ix])
            f.write(''.join(json.dumps([*key,*t],ensure_ascii=False)+'\n'for key,t in zip(ix,series,strict=True)))
            f.flush()
def compare():
    setup();cache=readcache()
    for row in (O/'additional.jsonl').read_text().splitlines():
        i,d,l,r,v,tx,s,e=json.loads(row);assert (i,d,l,r)not in cache;cache[i,d,l,r]=(v,tx,s,e)
    tasks=take(O/'ready.json')['tasks']
    plans=take(O/'choices.json');control=take(O/'strong.json')
    with (R/'additional.csv').open('w')as f:
        w=csv.writer(f);w.writerow(['i','article','mode','feasible','cap','context','input','count','ordered','span','selected','em','f1','em_first','f1_first'])
        for row,C0 in zip(plans,control,strict=True):
            i=row['qid'];q=tasks[i]
            if not row["feasible"]:continue
            for name,case in C0['arms'].items():
                t=[]
                for d,l,r,pos,c in case['positions']:
                    z,s,*_=cache[i,d,l,r]
                    t.append((z,-pos,s))
                value_,j,answer=max(t)
                em,F=eval_metrics(q['answers'],answer);fm,ff=eval_metrics(q['answers'],t[0][-1])
                w.writerow([i,q['article'],name,1,row['cap'],case['total'],case['total']+10*(3+len(q['read_ids'])),10,1,int(case['covered']),-j,em,F,fm,ff])
if __name__=='__main__':
    if '--metrics' not in sys.argv:work()
    if '--predict' not in sys.argv:compare()
