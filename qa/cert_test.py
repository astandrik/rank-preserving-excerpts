"""Independent tests of all completions, all prices, and all subsets in small fixed tables."""
from pathlib import Path
import sys,random,itertools,json,collections
sys.path.insert(0,str(Path(__file__).resolve().parent))
from certificates import *
def masks(n):return range(1<<n)
def direct(values,ids,edge,active=None,unknown=None):
    # Independent enumeration of every combination. A missing entry can
    # assume any integer. Greedy upward assignment is used only on large tests.
    if active is None:active=set()
    best=INF
    for plan in itertools.product(*[range(len(row))for row in values]):
        key=edge;c=0
        for i in reversed(range(len(ids))):
            pick=plan[i];z,b,_=values[i][pick]
            if pick>0 and (i,pick)not in active:
                if unknown=='forbid':break
                if unknown=='free':
                    z=key[0]
                    if (z,-ids[i])<=key:z+=1
            if (z,-ids[i])<=key:break
            key=(z,-ids[i]);c+=b
        else:best=min(best,c)
    return best
def synthetic(sizes,rng):
    n=len(sizes);names=list(range(n));rng.shuffle(names)
    rows=[]
    for i in range(n):
        # Forced nonincreasing full scores, ties ordered by ID.
        cells=[[2*(n-i),6,0,5]]
        for j in range(sizes[i]):
            cells.append([rng.randrange(-1,2*n+1),rng.randrange(1,6),j,j])
        rows.append([names[i],cells])
    return dict(i=0,edge=[0,-30],rows=rows)
def trial(row,explicit):
    ids,V=separate(row['rows']);edge=tuple(row['edge'])
    variables=[(i,j)for i,g in enumerate(V)for _,_,j in g if j]
    truth=direct(V,ids,edge)
    R0=inspect(row,False)
    assert truth==R0['optimum']
    cert=R0['cert'];costs=subset_costs(ids,V,edge)
    smallest=10**6
    examples=0
    for s in masks(len(variables)):
        watched={v for h,v in enumerate(variables)if s>>h&1}
        x,y=check(ids,V,edge,watched)
        minimum=direct(V,ids,edge,watched,'free')
        maximum=direct(V,ids,edge,watched,'forbid')
        assert (x,y)==(minimum,maximum),(x,y,minimum,maximum)
        if x==y:smallest=min(smallest,len(watched))
        free=[min([c for v,c,j in vs if j and (i,j)not in watched],default=INF)for i,vs in enumerate(V)]
        bycuts=min(c+t for c,t in zip(costs,sums(free)))
        assert bycuts==x
        if explicit:
            # For observed values in [-1,2n], moving upward from 0 never
            # needs a score above 3n. All unseen losing is a possible completion.
            hidden=[p for p in variables if p not in watched]
            m=INF;M=0
            vv=[g[:]for g in V]
            for zz in itertools.product(range(-1,3*len(ids)+1),repeat=len(hidden)):
                for (i,j),z in zip(hidden,zz):vv[i][j]=(z,vv[i][j][1],j)
                optimum=direct(vv,ids,edge);examples+=1
                m=min(m,optimum);M=max(M,optimum)
            assert (m,M)==(x,y)
    assert smallest==cert['opt'],(row,smallest,cert)
    return 1<<len(variables),examples
def main():
    rng=random.Random(17293)
    cases=[[1],[2],[1,1],[1,2],[2,1],[1,1,1]]
    counts=collections.Counter()
    for shape in cases:
        for _ in range(18):
            row=synthetic(shape,rng)
            q,l=trial(row,True);counts['tables']+=1;counts['subsets']+=q;counts['completions']+=l
    for shape in ([2,2],[2,2,1],[2,2,2],[1,2,1,1],[1,1,1,2]):
        for _ in range(64):
            q,l=trial(synthetic(shape,rng),False);counts['tables']+=1;counts['subsets']+=q
    # Same prices. Last one wins, any earlier disclosure can be losing.
    for n in [1,2,4,10,40]:
        trial0=dict(i=n,edge=[0,-1],rows=[[0,[[2,2,0,1]]+[[int(j==n-1),1,j,j]if j==n-1 else[-1,1,j,j] for j in range(n)]]])
        x=inspect(trial0,False)
        assert x['cert']['opt']==1 and x['methods']['path']['calls']==n
    counts['tie_tests']=5
    print(dict(counts))
    return counts
if __name__=='__main__':
    stats=main();(R/'certificate-tests.json').write_text(json.dumps(stats,indent=1)+'\n')
