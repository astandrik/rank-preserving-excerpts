"""Additional ordered-score maximizer. Labels enter only the separate oracle calculation."""
import sys,random,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from optimize import *

def score_tables(rows,edge,B):
    # Values are exact sums above the common threshold. Negative means unreachable.
    assert sum(x.full.score-edge[0] for x in rows)<2**63-1
    arrays=np.full((1,B+1),-1,dtype=np.int64);arrays[0,0]=0
    keys=[edge];steps=[]
    for row in reversed(rows):
        opts=sorted(row.viable,key=lambda x:(x.score,x.l,x.r))
        keys2=[key(row,x)for x in opts]
        current=np.full((len(opts),B+1),-1,np.int64)
        history=np.full((len(opts),B+1),-1,np.int32)
        best=np.full(B+1,-1,np.int64)
        parent=np.full(B+1,-1,np.int32)
        t=0
        for j,x in enumerate(opts):
            while t<len(keys)and keys[t]<keys2[j]:
                better=arrays[t]>best
                best[better]=arrays[t,better];parent[better]=t;t+=1
            if x.cost>B:continue
            ends=B+1-x.cost
            current[j,x.cost:]=np.where(best[:ends]>=0,best[:ends]+(x.score-edge[0]),-1)
            history[j,x.cost:]=parent[:ends]
        steps.append((opts,history))
        keys=keys2;arrays=current
    def get(cost):
        if cost is None:cost=int(arrays.max(axis=0).argmax())
        j=int(arrays[:,cost].argmax())
        if arrays[j,cost]<0:return None
        target=int(arrays[j,cost])
        ans=[]
        for opts,prev in reversed(steps):
            opt=opts[j];ans.append(opt)
            j=int(prev[j,cost]);cost-=opt.cost
            assert j>=0
        assert cost==0 and sum(x.score-edge[0]for x in ans)==target
        return tuple(ans)
    return get

def test():
    rng=random.Random(839)
    for _ in range(300):
        D=list(range(4));rng.shuffle(D)
        rows=[]
        for j in range(4):
            opts=[Option(rng.randint(1,6),rng.randint(1,7),k,k)for k in range(3)]
            f=Option(12-j,9,0,2);opts.append(f)
            rows.append(Row(D[j],f,0,opts,None))
        B=rng.randint(10,36);edge=(0,-4)
        plans={}
        for path in itertools.product(*(row.viable for row in rows)):
            if not all(key(rows[j],path[j])>key(rows[j+1],path[j+1])for j in range(3)):continue
            c=billing(path)
            if c<=B:plans[c]=max(plans.get(c,-1),sum(t.score for t in path))
        table=score_tables(rows,edge,B)
        for c in [None,*range(1,B+1)]:
            answer=table(c)
            got=-1 if answer is None else sum(x.score for x in answer)
            assert got==(max(plans.values(),default=-1)if c is None else plans.get(c,-1))

def work():
    setup();test()
    data=take(O/'ready.json');plans=take(O/'choices.json')
    Q=np.load(O/'queries.npy',allow_pickle=False);V=np.load(O/'docs.npy',mmap_mode='r',allow_pickle=False)
    Z=np.load(O/'scores.npy',allow_pickle=False);off=np.cumsum([0]+[len(x['ids'])+3 for x in data['docs']])
    rd=token('read')
    total=[];dur=[]
    for qi,plan in enumerate(plans):
        q=data['tasks'][qi];rows,edge=open_rows(qi,data,Q,V,Z,off)
        r=dict(qid=qi,oracle=None,arms={})
        if plan['feasible']:
            start=time.perf_counter_ns();tab=score_tables(rows,edge,plan['cap'])
            for name,goal in [('score_match',plan['arms']['protect']['total']),('score_cap',None)]:
                path=tab(goal)
                assert path is not None and billing(path)<=plan['cap']and (goal is None or billing(path)==goal)
                ks=[key(z,x)for z,x in zip(rows,path)]+[edge]
                assert all(a>b for a,b in zip(ks,ks[1:]))
                assert len(path)==10
                r['arms'][name]=dict(total=billing(path),ordered=True,covered=False,positions=[[z.doc,x.l,x.r,j,x.cost]for j,(z,x) in enumerate(zip(rows,path))])
            dur.append((time.perf_counter_ns()-start)/1e6)
            for rec in r['arms'].values():
                for d,l,u,j,c in rec['positions']:
                    assert len(rd.encode(span(data['docs'][d],l,u),add_special_tokens=False).ids)==c
        for row in rows:
            if row.doc!=q['source']:continue
            doc=data['docs'][row.doc]
            def hit(x):
                return any(doc['units'][x.l][0]<=a['answer_start'] and a['answer_start']+len(a['text'])<=doc['units'][x.r][1]for a in q['answers'])
            if not hit(row.full):continue
            for p in r['arms'].values():
                p['covered']=any(d==row.doc and hit(Option(0,c,l,u))for d,l,u,j,c in p['positions'])
            subset=[z if z.doc!=row.doc else z._replace(viable=[x for x in z.viable if hit(x)])for z in rows]
            r['oracle']=min(suffixes(subset,edge)[0])
            assert r['oracle']>=plan['arms']['minimum']['total']
        total.append(r)
    value(O/'strong.json',total)
    value(R/'strong-logic.json',dict(synthetic=300,table_ms_median=float(np.median(dur)),table_ms_p95=float(np.percentile(dur,95)),hash=hashlib.sha256((O/'strong.json').read_bytes()).hexdigest()))
    print(len(total),len(dur))
if __name__=='__main__':work()
