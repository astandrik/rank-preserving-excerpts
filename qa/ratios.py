"""Check the deterministic bounds and the adversarial families for price-distinct options."""
from pathlib import Path
import itertools,random,sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from certificates import *
def validate(groups,cheaper=False):
    case={'i':0,'edge':[0,-(len(groups)+1)],'rows':groups}
    ids,V=separate(groups);edge=tuple(case['edge']);n=len(ids)
    prices=[[c for z,c,j in row]for row in V];full=[t[0][0]for t in V]
    assert all(len(a)==len(set(a))for a in prices)
    if cheaper:assert all(max(a)==a[0] for a in prices)
    val=solve(V,ids,edge,[None]*n)[0]
    got=offline(ids,V,edge)
    cert=set(got['certificate'])
    cert_prefix=all((i,h)in cert for i,j in cert for h in range(1,len(V[i]))if prices[i][h]<prices[i][j])
    assert cert_prefix
    # Exact certificate by exhaustive subset search for small generated tables.
    pts=[(i,j)for i,g in enumerate(prices)for j in range(1,len(g))]
    if len(pts)<=6:
        for b in range(len(cert)):
            assert all(check(ids,V,edge,set(s))!=(val,val)for s in itertools.combinations(pts,b))
    def read(i,j):return V[i][j][0]
    y=online(ids,prices,full,edge,read)
    cost=len(y['calls']);assert y['value']==val
    A=sum(min(g)<g[0]for g in prices)
    if n==1:assert cost==len(cert)
    elif n==2:
        assert 2*cost<=3*len(cert)
        if cheaper:assert 3*cost<=4*len(cert)
    else:assert cost<=(n-1)*len(cert)
    known=set()
    for a,b,h in y['trace']:
        batch=y['calls'][len(known):len(known)+h]
        if a<val:
            assert set(batch)&cert
            if not known or h==n:assert set(batch)<=cert
        known.update(batch)
    return cost,len(cert)
def two(general,first):
    # The first tested middle-price option fails and the other passes.
    left=[1,[[6,3],[2,1],[5 if first==1 else -1,2]]]
    right=[2,[[4,1],[1 if first==0 else -1,2]]] if general else [2,[[1,3],[4,1],[1 if first==0 else -1,2]]]
    return [left,right]
def adversary(k,n,failed,perms=None):
    # Distinct scores across positions suffice. q_i > q_(i+1) already numerically.
    X=[]
    for i in range(k-1):
        lo=2*k-i
        success=n-1 if perms is None else perms[i]
        opts=[[lo,n+2],[lo,1]]+[[4*k-i if i!=failed and h==success else -1,h+2]for h in range(n)]
        X.append([i+1,opts])
    X.append([k,[[k,(k-1)*n+2],[3*k,1]]])
    ids,V=separate(X);edge=(0,-k-1);full=[g[0][0]for g in V];prices=[[c for z,c,j in t]for t in V]
    C={(i,1)for i in range(k)}|{(failed,h+2)for h in range(n)}
    val=k-1+((k-1)*n+2)
    assert check(ids,V,edge,C)==(val,val)
    # Each observation is indispensable even after revealing every other entry.
    allprobes={(i,j)for i,row in enumerate(V)for _,_,j in row if j}
    for item in C:
        low,high=check(ids,V,edge,allprobes-{item})
        assert low<val or high>val
    a=online(ids,prices,full,edge,lambda i,j:V[i][j][0])
    assert a['value']==val and len(a['calls'])<=(k-1)*len(C)
    return len(a['calls']),len(C)
def main():
    rng=random.Random(4445)
    reps=0;tests=0
    for general in [False,True]:
        winners=[]
        for i in range(2):
            z=two(general,i);u,v=validate(z,not general)
            assert v==2+int(not general)
            winners.append(u/v);reps+=1
        assert max(winners)==(3/2 if general else 4/3)
    # Exhaust all possible scores of both proper alternatives on both sides,
    # including real ID reversals. Full scores are fixed and strictly ordered.
    for ids in [[1,2],[2,1]]:
        for a,b,c,d in itertools.product([-1,0,1,2,3],repeat=4):
            for k in (0,1):
                g=[[ids[0],[[5,3],[a,1],[b,2]]],[ids[1],[[2,3 if not k else 1],[c,1 if not k else 3],[d,2]]]]
                validate(g,not k);tests+=1
    for n in range(1,7):
        for _ in range(400):
            P=[];ids=list(range(1,n+1));rng.shuffle(ids)
            for i,name in enumerate(ids):
                count=rng.choice([0,1,1,2])if n<=4 else rng.choice([0,1])
                costs=rng.sample(range(1,10),count+1)
                P.append([name,[[2*(n-i),costs[0]]]+[[rng.randint(-1,2*n),costs[h+1]]for h in range(count)]])
            validate(P);tests+=1
    count=0;step=0
    for k in range(3,11):
        for n in [1,2,3,5,11,37,113]:
            for bad in range(k-1):
                u,v=adversary(k,n,bad)
                assert v==n+k;count+=1
        for _ in range(12):
            n=rng.randrange(1,40);perm=[rng.randrange(n)for x in range(k-1)]
            adversary(k,n,rng.randrange(k-1),perm);count+=1
    for k in range(1,9):
        for t in range(1,10):
            ids=list(range(1,k+1));price=[[1]+[1]*t for _ in ids];price[-1][0]=2
            ask=online(ids,price,[2]*k,(0,-k-1),lambda i,j:1 if i==k-1 and j==t else -1)
            assert len(ask['calls'])==k*t and ask['value']==k
            step+=1
    data=dict(distinct_samples=tests,two_layer_examples=reps,and_or_checks=count,tie_sharp_checks=step)
    print(data);(R/'ratio-tests.json').write_text(json.dumps(data,indent=1)+'\n')
if __name__=='__main__':main()
