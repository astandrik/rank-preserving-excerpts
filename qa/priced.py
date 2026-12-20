"""Weighted offline certificates. Fees are known per-probe costs, separate from reader length."""
import sys,json,random,itertools,time,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from certificates import *
def certificate(ids,V,edge,fees,D):
    k=len(V);opt=D[0];g=[opt-s for s in D]
    assert all(row[0]==0 and all(u>0 for u in row[1:])for row in fees)
    levels=[sorted(set(c for z,c,j in t if j))+[INF]for t in V]
    fees_below=[[sum(fees[i][j]for z,c,j in V[i] if c<p) for p in prices]for i,prices in enumerate(levels)]
    start=tuple(sum(x<g[1<<i]for x in u)for i,u in enumerate(levels))
    mult=1+sum(max(f)for f in fees)
    best=INF;seen=set();proof=None
    def branch(state):
        nonlocal best,proof
        if state in seen:return
        seen.add(state)
        total=sum(a[s]for a,s in zip(fees_below,state))
        if total>=best:return
        u=[levels[i][l]for i,l in enumerate(state)]
        lhs=sums(u)
        s=next((mask for mask,c in enumerate(g)if lhs[mask]<c),0)
        if s:
            while s:
                bit=s&-s;i=bit.bit_length()-1;s^=bit
                branch(state[:i]+(state[i]+1,)+state[i+1:])
        else:
            aug=[[(z,c*mult+(fees[i][j]if c>=u[i]else 0),j)for z,c,j in t]for i,t in enumerate(V)]
            v,_,p=solve(aug,ids,edge,[None]*k)
            assert v//mult==opt
            if total+v%mult<best:
                best=total+v%mult
                proof={(i,j)for i,t in enumerate(V)for z,c,j in t if j and (c<u[i] or j==p[i])}
    branch(start)
    assert check(ids,V,edge,proof)==(opt,opt)
    assert sum(fees[i][j]for i,j in proof)==best
    return best

def fee_online(ids,prices,full,edge,expose,fees):
    n=len(ids);known=[[(z,c[0],0)]for z,c in zip(full,prices)]
    paid={};residual={(i,j):w for i,row in enumerate(fees)for j,w in enumerate(row)if j}
    dual=0;steps=0;M=0;totalk=0
    while True:
        free=[None]*n
        for i,j in residual:
            v=(prices[i][j],-j)
            if free[i]is None or v<free[i]:free[i]=v
        low=solve(known,ids,edge,free)[0]
        high=solve(known,ids,edge,[None]*n)[0]
        if low==high:break
        # A price perturbation tests whether a free layer occurs in any low-cost optimum.
        live=set()
        for i,t in enumerate(free):
            if t is None:continue
            pert=free[:];pert[i]=(t[0]-1,t[1])
            if solve(known,ids,edge,pert)[0]<low:live.add(i)
        witness=[(i,j)for i,j in residual if i in live and prices[i][j]==free[i][0]]
        assert witness
        d=min(residual[x]for x in witness);dual+=d;M=max(M,len(witness));steps+=1
        for x in witness:
            residual[x]-=d
            if not residual[x]:
                i,j=x
                known[i].append((expose(i,j),prices[i][j],j))
                paid[x]=fees[i][j];del residual[x]
    assert sum(paid.values())<=dual*M
    return low,sum(paid.values()),len(paid),dual,M,steps
def one(case,fees,raw=None):
    ids,V=separate(case['rows']);edge=tuple(case['edge'])
    paths=subset_costs(ids,V,edge)
    opt=certificate(ids,V,edge,fees,paths)
    prices=[[c for z,c,j in row]for row in V];full=[t[0][0]for t in V]
    observed=set()
    def read(i,j):
        assert (i,j)not in observed
        observed.add((i,j));return V[i][j][0]
    true,paid,calls,dual,width,steps=fee_online(ids,prices,full,edge,read,fees)
    assert dual<=opt<=paid<=width*opt and true==paths[0]
    assert check(ids,V,edge,observed)==(true,true)
    if raw is None:
        var=[(i,j)for i,row in enumerate(V)for _,_,j in row if j]
        smallest=INF
        for mask in masks(len(var)):
            watched={v for t,v in enumerate(var)if mask>>t&1}
            if check(ids,V,edge,watched)==(true,true):
                smallest=min(smallest,sum(fees[i][j]for i,j in watched))
        assert smallest==opt
        return
    fixed=sum(fees[i][j]for i,j in raw['methods']['path']['queries'])
    assert fixed>=opt
    return dict(i=case['i'],all_fees=sum(map(sum,fees)),oracle=opt,path_fee=fixed,balanced_fee=paid,balanced_calls=calls,
                dual=dual,max_witness=width,steps=steps)
def masks(n):return range(1<<n)
def main():
    from cert_test import synthetic
    rng=random.Random(3082)
    for j in range(180):
        case=synthetic(rng.choice([[2,1,2],[2,2],[1,2,2,1]]),rng)
        fees=[[0]+[rng.randint(1,9) for _ in row[1:]]for d,row in case['rows']]
        one(case,fees)
    print('controls',180,flush=True)
    docs=json.loads((D/'tmp/qa/ready.json').read_text())['docs']
    for src,res,out in [('oracle-input','certificates','initial'),('holdout-oracle','holdout-cert','followup')]:
        if not (R/(src+'.json')).exists():continue
        cases=json.loads((R/(src+'.json')).read_text())
        receipts=json.loads((R/(res+'.json')).read_text())
        results=[]
        for n,(case,b)in enumerate(zip(cases,receipts,strict=True)):
            fees=[[0]+[sum(x[2]for x in docs[d]['units'][l:r+1])+3 for z,c,l,r in row[1:]]for d,row in case['rows']]
            results.append(one(case,fees,b))
        (R/('priced-'+out+'.json')).write_text(json.dumps(results,indent=1)+'\n')
        print(out,{k:sum(x[k]for x in results)for k in ('oracle','all_fees','path_fee','balanced_fee','balanced_calls','steps')})
if __name__=='__main__':main()
