"""Exact suffix DP for a context budget and an exactly matched unanchored control."""
import sys,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from typing import NamedTuple
class Option(NamedTuple):
    score:int
    cost:int
    l:int
    r:int
class Row(NamedTuple):
    doc:int
    full:Option
    anchor:int
    viable:list
    independent:object
def key(row,x):return (x.score,-row.doc)
def open_rows(qi,meta,Q,V,Z,off):
    candidates=np.argsort(-Z[qi],kind='stable')[:11]
    threshold=(int(Z[qi,candidates[10]])*128,-int(candidates[10]))
    raw=Q[qi].astype(np.float64)
    rows=[];skip=set(meta['skip'])
    for d0 in candidates[:10]:
        d=int(d0);doc=meta['docs'][d]
        vec=V[off[d]:off[d+1]]
        assert len(vec)==len(doc['ids'])+3
        h=(raw@vec.astype(np.float64).T).astype(np.float32)
        base=h[:,[0,1,-1]].max(axis=1)
        mx=[];p=[0];s=0
        for _,_,k,cost in doc['units']:
            keep=[j+2 for j in range(s,s+k)if doc['ids'][j]not in skip]
            s+=k
            mx.append(np.maximum(base,h[:,keep].max(axis=1)) if keep else base)
            p.append(p[-1]+cost)
        assert s==len(doc['ids'])
        levels=np.stack(mx).astype(np.float64)*2**55
        assert (np.rint(levels)==levels).all() and np.max(np.abs(levels))<2**56
        levels=levels.astype(np.int64)
        a=[]
        for u in range(len(mx)):
            scores=np.maximum.accumulate(levels[u:],axis=0).sum(axis=1)
            for r,score in enumerate(scores,start=u):a.append(Option(int(score),p[r+1]-p[u],u,r))
        full=a[len(mx)-1]
        assert full.cost==doc['read'] and full.score==int(Z[qi,d])*128 and full.l==0 and full.r==len(mx)-1
        anchor=max((x for x in a if x.l==x.r),key=lambda x:x.score).l
        choice=min((x for x in a if x.cost*5<=full.cost*3),key=lambda x:(-x.score,x.cost,x.l,x.r),default=None)
        opts=[x for x in a if (x.score,-d)>threshold]
        rows.append(Row(d,full,anchor,opts,choice))
    return rows,threshold
def suffixes(rows,edge,r=0,exact=None):
    # A pair (threshold, path) for each feasible cost. threshold is the
    # *minimum* leading score/ID key possible for that suffix cost.
    out=[None]*(len(rows)+1);out[-1]={0:(edge,())}
    for j in reversed(range(len(rows))):
        row=rows[j];nxt=out[j+1];dp={}
        for x in row.viable:
            if j<r and not x.l<=row.anchor<=x.r:continue
            k=key(row,x)
            for cost,(threshold,path)in nxt.items():
                if k<=threshold:continue
                c=cost+x.cost
                if exact is not None and c>exact:continue
                if c not in dp or k<dp[c][0]:dp[c]=(k,(x,*path))
        if exact is None:
            # Cross-cost dominance is legal only in the cap/minimum problem.
            last=None
            opt={}
            for c in sorted(dp):
                if last is None or dp[c][0]<last:opt[c]=dp[c];last=dp[c][0]
            dp=opt
            assert dp
        out[j]=dp
    return out
def billing(path):return sum(x.cost for x in path if x)
def choose(rows,edge):
    n=len(rows);full=tuple(z.full for z in rows)
    org=billing(full);B=(3*org)//5
    uncon=suffixes(rows,edge)
    def head(r,tables):
        s=tables[r]
        return full[:r]+s[min(s)][1]
    minimum=head(0,uncon)
    feasible=billing(minimum)<=B
    drop=[];used=0
    for x in full:
        if x.cost+used>B:break
        drop.append(x);used+=x.cost
    options={'full':full,'minimum':minimum,'drop':tuple(drop)+(None,)*(n-len(drop)),'local':tuple(x.independent for x in rows)}
    detail={'cap':B,'feasible':feasible,'prefix':0,'anchor':0,'restored':0,'matched_prefix':0}
    if feasible:
        f=max(j for j in range(n+1)if billing(head(j,uncon))<=B)
        options['prefix']=head(f,uncon)
        required=int(f>0)
        for r in range(n,required-1,-1):
            table=suffixes(rows,edge,r) if r else uncon
            if billing(head(required,table))<=B:break
        g=max(t for t in range(required,r+1) if billing(head(t,table))<=B)
        options['protect']=path=head(g,table)
        cost=billing(path)
        eql=suffixes(rows,edge,exact=cost)
        for h in range(n,-1,-1):
            z=cost-billing(full[:h])
            if z in eql[h]:break
        assert z in eql[h]
        options['matched']=full[:h]+eql[h][z][1]
        assert billing(options['matched'])==cost<=B
        assert all(x.l<=row.anchor<=x.r for row,x in zip(rows[:r],path[:r]))
        detail.update(prefix=f,anchor=r,restored=g,matched_prefix=h)
    else:
        for mode in ('prefix','protect','matched'):options[mode]=full
    return options,detail
def brute():
    import itertools
    randomizer=random.Random(692)
    for case in range(600):
        rows=[]
        names=list(range(3));randomizer.shuffle(names)
        for j in range(3):
            best=80-12*j
            opts=[Option(randomizer.randint(2,best),randomizer.randrange(1,12),k,k)for k in range(3)]
            full=Option(best,15,0,2);opts.append(full)
            rows.append(Row(names[j],full,max(opts[:3],key=lambda x:x.score).l,opts,None))
        e=(1,-4)
        choices=[u for u in itertools.product(*(x.viable for x in rows))
            if all(key(rows[j],u[j])>key(rows[j+1],u[j+1])for j in range(2))]
        arms,d=choose(rows,e)
        assert billing(arms['minimum'])==min(map(billing,choices))
        if not d['feasible']:continue
        def prefix(u):return next((j for j,x in enumerate(u)if x!=rows[j].full),len(u))
        def protection(u):return next((j for j,x in enumerate(u)if not x.l<=rows[j].anchor<=x.r),len(u))
        def obj(u):return prefix(u)>0,protection(u),prefix(u),-billing(u)
        valid=[u for u in choices if billing(u)<=d['cap']]
        assert obj(arms['protect'])==max(map(obj,valid))
        assert prefix(arms['matched'])==max(prefix(u)for u in valid if billing(u)==billing(arms['protect']))
        assert (prefix(arms['prefix']),-billing(arms['prefix']))==max((prefix(u),-billing(u))for u in valid)
def solve():
    setup();brute()
    meta=take(O/'ready.json')
    docs=meta['docs'];queries=meta['tasks']
    Q=np.load(O/'queries.npy',allow_pickle=False)
    D=np.load(O/'docs.npy',mmap_mode='r',allow_pickle=False)
    Z=np.load(O/'scores.npy',allow_pickle=False)
    off=np.cumsum([0]+[len(x['ids'])+3 for x in docs]);assert len(D)==off[-1]
    reader=token("read");ret=token("retrieve");choices=[]
    elapsed=time.perf_counter()
    cost_ns=[]
    for qi,q in enumerate(queries):
        st=time.perf_counter_ns()
        items,edge=open_rows(qi,meta,Q,D,Z,off)
        options,detail=choose(items,edge)
        cost_ns.append(time.perf_counter_ns()-st)
        ans=dict(qid=qi,article=q['article'],edge=edge,**detail,arms={})
        for mode,path in options.items():
            keylist=[];covered=False;pieces=[]
            for pos,x in enumerate(path):
                if x is None:continue
                item=items[pos];doc=docs[item.doc]
                raw=span(doc,x.l,x.r)
                assert len(reader.encode(raw,add_special_tokens=False).ids)==x.cost
                l=doc['units'][x.l][0];r=doc['units'][x.r][1]
                n0=sum(t[2]for t in doc['units'][:x.l]);n1=sum(t[2]for t in doc['units'][:x.r+1])
                assert ret.encode(raw,add_special_tokens=False).ids==doc['ids'][n0:n1]
                if item.doc==q['source']:
                    covered=any(l<=a['answer_start'] and a['answer_start']+len(a['text'])<=r for a in q['answers'])
                keylist.append(key(item,x))
                pieces.append([item.doc,x.l,x.r,pos,x.cost])
            ordered=(len(path)==len(keylist) and all(a>b for a,b in zip(keylist,keylist[1:]+[edge])))
            if mode not in ['drop','local']:assert ordered
            ans['arms'][mode]=dict(positions=pieces,total=billing(path),covered=covered,ordered=ordered)
        assert ans['arms']['drop']['total']<=detail['cap'] and ans['arms']['local']['total']<=detail['cap']
        choices.append(ans)
    value(O/'choices.json',choices)
    stats=dict(queries=len(choices),feasible=sum(r['feasible']for r in choices),
             thresholds={str(b):sum(100*r['arms']['minimum']['total']<=b*r['arms']['full']['total']for r in choices)for b in [40,50,60,70,80]},
             unique_pairs=len({(a['qid'],d,l,u)for a in choices for arm in a['arms'].values()for d,l,u,*_ in arm['positions']}),
             diagnostics='600 brute checks',hash=hashlib.sha256((O/'choices.json').read_bytes()).hexdigest())
    value(R/'planned.json',stats)
    value(R/'planning-time.json',dict(total=time.perf_counter()-elapsed,solve_ms=np.quantile(cost_ns,[0.50,0.95,0.99]).tolist(),unit='nanoseconds'))
    print(stats)
if __name__=='__main__':solve()
