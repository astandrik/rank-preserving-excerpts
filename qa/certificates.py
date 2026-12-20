"""Minimum disclosure for ordered crops. Only online() is a search algorithm.
The offline auditor sees all scores. Costs (token lengths) are public integers.
"""
import csv,json,math,statistics,itertools,random,sys,hashlib,time
from collections import Counter
from pathlib import Path
D=Path(__file__).resolve().parents[1];R=D/'results/qa'
INF=10**18
def extend(suffix,known,doc,free=None):
    """Cost-sorted suffix frontier. Nodes are (cost,key,path).
    Free is (price,tag). Its score may be any integer."""
    best={}
    for z,c,j in known:
        key=(z,-doc)
        for v,k,path in suffix:
            if key>k:
                prev=best.get(v+c)
                if prev is None or key<prev[0]:best[v+c]=(key,(j,*path))
                break
    if free is not None:
        c,j=free
        for v,k,path in suffix:
            key=(k[0]+int(-doc<=k[1]),-doc)
            prev=best.get(v+c)
            if prev is None or key<prev[0]:best[v+c]=(key,(j,*path))
    out=[]
    for c,(k,path)in sorted(best.items()):
        if not out or k<out[-1][1]:out.append((c,k,path))
    return out
def solve(known,ids,edge,free):
    states=[(0,edge,())]
    for j in reversed(range(len(ids))):states=extend(states,known[j],ids[j],free[j])
    assert states
    return states[0]
def separate(rows):
    ids=[d for d,_ in rows]
    values=[[(t[0],t[1],j)for j,t in enumerate(opts)]for d,opts in rows]
    return ids,values
def online(ids,prices,full,edge,expose,method='path'):
    """Only public prices, IDs, threshold, known full values and a paid callback."""
    n=len(ids); seen=[[(full[i],cost[0],0)]for i,cost in enumerate(prices)]
    seq=[sorted(range(1,len(c)),key=lambda j:(c[j],j))for c in prices]
    pos=[0]*n; calls=[];trace=[]
    def probe(i,j):
        assert j==seq[i][pos[i]]
        v=expose(i,j)
        calls.append((i,j));pos[i]+=1;seen[i].append((v,prices[i][j],j))
    while True:
        avail=[i for i in range(n) if pos[i]<len(seq[i])]
        free=[None]*n
        for i in avail:
            j=seq[i][pos[i]];free[i]=(prices[i][j],-j)
        low,_,optimist=solve(seen,ids,edge,free)
        high,_,witness=solve(seen,ids,edge,[None]*n)
        assert low<=high
        if trace:assert low>=trace[-1][0] and high<=trace[-1][1]
        if low==high:return dict(value=low,calls=calls,rounds=len(trace),trace=trace,chain=witness)
        use=[i for i,x in enumerate(optimist) if x<0];assert use
        if method=='uniform':use=avail
        if method=='last':use=use[-1:]
        if method=='first':use=use[:1]
        if method=='cheapest':
            price=min(free[i][0]for i in avail)
            use=[i for i in avail if free[i][0]==price]
        if method=='width4':
            use=sorted(use,key=lambda i:(free[i][0],i))[:4]
        trace.append([low,high,len(use)])
        for i in use:probe(i,seq[i][pos[i]])
def subset_costs(ids,values,edge):
    n=len(ids);tab=[None]*(1<<n)
    def rec(i,s,frontier):
        if i<0:
            tab[s]=frontier[0][0]if frontier else INF
            return
        rec(i-1,s,extend(frontier,values[i],ids[i]))
        rec(i-1,s|(1<<i),extend(frontier,[],ids[i],(0,-1)))
    rec(n-1,0,[(0,edge,())])
    return tab
def sums(v):
    a=[0]
    for t in v:a+=[x+t for x in a]
    return a
def offline(ids,V,edge,ref=None,initial=None):
    """Find a minimum offline certificate, including the best choice of optimal chain."""
    n=len(ids)
    if ref is None:ref=subset_costs(ids,V,edge)
    val=ref[0]
    demands=[max(0,val-z)for z in ref]
    prices=[Counter(c for _,c,j in row if j) for row in V]
    levels=[sorted(g)+[INF]for g in prices]
    solo=[demands[1<<i]for i in range(n)]
    start=tuple(sum(c<d for c in g)for g,d in zip(levels,solo))
    fast=[list(itertools.accumulate((g[c]for c in sorted(g)),initial=0))for g in prices]
    mandatory=sum(row[i]for row,i in zip(fast,start))
    def retained(at):
        return sum(a[b] for a,b in zip(fast,at))
    def cuts(at):
        u=[arr[t]for arr,t in zip(levels,at)]
        total=sums(u)
        bad={s:d-total[s]for s,d in enumerate(demands)if d>total[s]}
        return u,bad
    def witness(u):
        P=[[(z,(n+1)*c+int(j>0 and c>=u[i]),j)for z,c,j in row]for i,row in enumerate(V)]
        cost,_,path=solve(P,ids,edge,[None]*n)
        assert cost//(n+1)==val
        return cost%(n+1),path
    base_extra,_=witness([levels[i][q]for i,q in enumerate(start)])
    best=sum(len(x)-1 for x in V)+1;opt=None
    tested=set();leaves=0
    def dfs(at):
        nonlocal best,opt,leaves
        if at in tested:return
        tested.add(at)
        bound=retained(at)
        if bound>=best:return
        u,bad=cuts(at)
        if not bad:
            leaves+=1
            extra,path=witness(u)
            if bound+extra<best:best=bound+extra;opt=(at,path)
            return
        # A violated inequality persists unless at least one involved cost class is inspected.
        s=min(bad,key=lambda z:(z.bit_count(),-bad[z]))
        for i in sorted((i for i in range(n)if s>>i&1),key=lambda j:(prices[j][u[j]],u[j]-levels[j][at[j]+1])):
            nxt=at[:i]+(at[i]+1,)+at[i+1:]
            dfs(nxt)
    dfs(start)
    assert opt
    at,path=opt
    proof=[(i,j)for i,row in enumerate(V)for z,c,j in row if j and(c<levels[i][at[i]]or path[i]==j)]
    assert len(proof)==best
    assert check(ids,V,edge,set(proof))==(val,val)
    return dict(opt=best,certificate=proof,witness=path,visits=len(tested),solo=mandatory,solo_witness=mandatory+base_extra,leaves=leaves)
def check(ids,V,edge,proof):
    known=[[x for x in row if x[2]==0 or(i,x[2])in proof]for i,row in enumerate(V)]
    hidden=[min(((c,-j)for z,c,j in row if j and(i,j)not in proof),default=None)for i,row in enumerate(V)]
    return solve(known,ids,edge,hidden)[0],solve(known,ids,edge,[None]*len(V))[0]
def inspect(record,all_methods=True,small=False):
    edge=tuple(record['edge']);ids,V=separate(record['rows']);n=len(V)
    prices=[[c for z,c,j in row]for row in V];full=[x[0][0]for x in V]
    truth=solve(V,ids,edge,[None]*n)[0]
    cuts=subset_costs(ids,V,edge);assert truth==cuts[0]
    cert=offline(ids,V,edge,cuts)
    tie_extra=sum(max(Counter(row[1:]).values(),default=1)-1 for row in prices)
    methods={};size=sum(len(g)-1 for g in V);chunks=sum(sum(row[1:])for row in prices)
    for key in (['path','first','last','uniform','cheapest','width4'] if all_methods else ['path']):
        pay=[]
        def query(i,j):
            pay.append((i,j));return V[i][j][0]
        ans=online(ids,prices,full,edge,query,key)
        ns=len(pay)
        assert ns==len(set(pay)) and pay==ans['calls']
        assert check(ids,V,edge,set(pay))==(truth,truth)
        assert truth==ans['value'] and ns>=cert['opt']
        if key in ('path','width4','first','last'):assert ns<=n*cert['opt']+tie_extra
        ks=[(V[i][j][0],-ids[i])for i,j in enumerate(ans['chain'])]+[edge]
        assert all(a>b for a,b in zip(ks,ks[1:]))
        assert sum(prices[i][j]for i,j in enumerate(ans['chain']))==truth
        assert all(j==0 or (i,j)in pay for i,j in enumerate(ans['chain']))
        methods[key]=dict(calls=ns,rounds=ans['rounds'],tokens=sum(prices[i][j]for i,j in pay))
        if key=='path':methods[key].update(witness=ans['chain'],queries=pay)
    return dict(i=record['i'],optimum=truth,full=sum(row[0]for row in prices),exhaustive=size,prices=chunks,
          methods=methods,cert=cert,tie_extra=tie_extra)
def main():
    entries=json.loads((R/'oracle-input.json').read_text())
    data=[];start=time.monotonic()
    for row in entries:
        r=inspect(row);data.append(r)
        if len(data)%8==0:print(len(data),r['cert']['visits'],time.monotonic()-start,flush=True)
    (R/'certificates.json').write_text(json.dumps(data,separators=(',',':'))+'\n')
    print('sum',[(k,sum(r[k]for r in data))for k in ['full','optimum','exhaustive','prices']])
    print('cert',[(k,sum(r['cert'][k]for r in data))for k in ['opt','solo','solo_witness','visits']])
    print({k:[sum(r['methods'][k][s]for r in data)for s in ('calls','rounds','tokens')]for k in data[0]['methods']})
if __name__=='__main__':main()
