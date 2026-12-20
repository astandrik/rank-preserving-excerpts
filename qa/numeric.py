"""Compare true integer sums to dense-score completions using only observed anchors."""
from pathlib import Path
import sys,json,statistics
sys.path.insert(0,str(Path(__file__).resolve().parent))
from certificates import *
def compressed(a,extra):
    levels=sorted(set(a));return {x:i*extra for i,x in enumerate(levels)}
def observed_only(case):
    ids,entries=separate(case['rows']);k=len(ids)
    prices=[[p[1]for p in g]for g in entries]
    known=[[r[0]]for r in entries]
    edge=tuple(case['edge']);queue=[sorted(range(1,len(g)),key=lambda j:(c[j],j))for g,c in zip(entries,prices)]
    trace=[]
    while True:
        a=[z for r in known for z,_,_ in r]+[edge[0]]
        C=compressed(a,k+1)   # No unseen score used to construct the numerical grid.
        m=[[(C[z],c,h)for z,c,h in r]for r in known]
        e=(C[edge[0]],edge[1])
        f=[(cost[t[0]],-t[0]) if t else None for cost,t in zip(prices,queue)]
        low,_,p=solve(m,ids,e,f)
        high,_,win=solve(m,ids,e,[None]*k)
        if low==high:return low,win,trace
        picked=[]
        for i,b in enumerate(p):
            if b<0:
                assert queue[i][0]==-b
                j=queue[i].pop(0);picked.append([i,j])
        assert picked
        for i,j in picked:known[i].append(entries[i][j])
        trace+=picked
def test_lattice():
    data=dict(rows=[[3,[[3,3],[1,1]]],[2,[[2,4],[1,1],[-1,2]]]],edge=[0,-1],i=0)
    assert inspect(data)['cert']['opt']==2
    for _,row in data['rows']:
        for t in row:t[0]*=3
    assert inspect(data)['cert']['opt']==3
def main():
    test_lattice()
    result={}
    for inp,rec in [('oracle-input','certificates'),('holdout-oracle','holdout-cert')]:
        data=json.loads((R/(inp+'.json')).read_text())
        audit=json.loads((R/(rec+'.json')).read_text())
        stats=dict(cases=len(data),ties=0,proper_price_ties=0,full_price_ties=0,delta_sum=0)
        gaps=[];ties=[];diffs=[];gain=[]
        for x,rr in zip(data,audit,strict=True):
            ids,V=separate(x['rows']);k=len(ids)
            z=[a for row in V for a,c,j in row]+[x['edge'][0]]
            s=sorted(set(z));g=min(b-a for a,b in zip(s,s[1:]))
            gaps.append(g);assert g>=k+1
            if len(s)<len(z):stats['ties']+=1
            assert s[0]>-32*2**48 and s[-1]+k<32*2**48
            final,wit,pay=observed_only(x)
            assert final==rr['optimum']and list(wit)==rr['methods']['path']['witness']and pay==rr['methods']['path']['queries']
            C=compressed(z,k+1)
            mapped=dict(i=x['i'],edge=[C[x['edge'][0]],x['edge'][1]],rows=[[d,[[C[v],p]for v,p,*_ in o]]for d,o in x['rows']])
            ids1,V1=separate(mapped['rows'])
            assert subset_costs(ids,V,tuple(x['edge']))==subset_costs(ids1,V1,tuple(mapped['edge']))
            stats['proper_price_ties']+=int(rr['tie_extra']>0)
            stats['full_price_ties']+=int(any(p==g0[0][1]for g0 in V for _,p,j in g0 if j))
            ties.append(max(max(Counter(y[1]for y in v[1:]).values(),default=1)for v in V))
            diffs.append(rr['cert']['opt']-rr['cert']['solo_witness'])
            gain.append(rr['tie_extra'])
        stats.update(min_lattice_spacing=min(gaps),min_real_spacing=min(gaps)/2**48,
            max_multiplicity=max(ties),median_max_multiplicity=statistics.median(ties),
            median_joint_increment=statistics.median(diffs),max_joint_increment=max(diffs),delta_sum=sum(gain))
        print(inp,stats,flush=True)
        result[inp]=stats
    (R/'numeric.json').write_text(json.dumps(result,indent=1)+'\n')
if __name__=='__main__':main()
