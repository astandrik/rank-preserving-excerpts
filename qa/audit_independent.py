"""Independent certificate audit. No import of the optimizing or scoring code.
Ranks become weak numeric inequalities. Search branches on literal probe identities.
"""
import itertools,json,sys,time,random
from pathlib import Path
D=Path(__file__).resolve().parents[1];R=D/'results/qa'
BIG=10**10
def create(case):
    # Compress all *true observed* adjusted score levels for this offline checker.
    out,neg=case['edge'];nxt=-neg;offs=0
    layout=[]
    for doc,cells in case['rows'][::-1]:
        offs+=int(doc>nxt);nxt=doc
        layout.append([(z-offs,c)for z,c,*_ in cells])
    layers=layout[::-1]
    # Index by exact (document, option), including ties as different bits.
    catalog=[]
    for i,g in enumerate(layers):
        catalog.extend((i,j)for j in range(1,len(g)))
    addr={pair:1<<j for j,pair in enumerate(catalog)}
    levels=sorted({out}|{z for g in layers for z,c in g if z>=out})
    index={z:i for i,z in enumerate(levels)}
    # Dense DP at levels of known scores and the threshold. Unknown positions
    # can copy the next level exactly, so no other levels are needed.
    T=[]
    for i,g in enumerate(layers):
        a=[(index.get(z,-1),c,addr.get((i,j),0))for j,(z,c)in enumerate(g)]
        T.append(sorted(a,key=lambda q:q[1]))
    allmask=(1<<len(addr))-1
    return out,layers,T,addr,allmask,levels

def audit(case,receipt):
    edge,rows,tasks,addr,allmask,levels=create(case)
    k=len(tasks);n=len(levels)
    def optimum(known,mode):
        # Index is the exact adjusted leading score of the suffix.
        # Entry is (cost, bitset of missing options used by this solution).
        base={0:(0,0)}
        for items in tasks[::-1]:
            new={}
            best=(BIG,0);lim=[]
            for i in range(n):
                if i in base:best=min(best,base[i])
                lim.append(best)
            for rank,weight,bit in items:
                hidden=bit and not known&bit
                if hidden and mode=='reject':continue
                if hidden and mode=='flex':
                    for r,(u,b)in base.items():
                        candidate=(u+weight,b|bit)
                        if r not in new or candidate<new[r]:new[r]=candidate
                elif rank>=0 and lim[rank][0]<BIG:
                    cost,bits=lim[rank]
                    gain=weight if mode!='expose'else (k+1)*weight+int(bool(hidden))
                    candidate=(cost+gain,bits|(bit if hidden else 0))
                    if rank not in new or candidate<new[rank]:new[rank]=candidate
            base=new
        return min(base.values())
    target=optimum(allmask,'reject')[0]
    assert target==receipt['optimum']
    def match(proof):
        bits=sum(addr[i,j] for i,j in proof)
        assert bits.bit_count()==len(proof)
        assert optimum(bits,'flex')[0]==target==optimum(bits,'reject')[0]
        return len(proof)
    limit=match(receipt['cert']['certificate'])
    online=match(receipt['methods']['path']['queries'])
    assert limit==receipt['cert']['opt'] and online==receipt['methods']['path']['calls']
    # Determine indispensable observations by allowing exactly one actual alternative to vary.
    forced=0
    for bit in addr.values():
        if optimum(allmask^bit,'flex')[0]<target:forced|=bit
    assert forced.bit_count()==receipt['cert']['solo']
    visited=set()
    def cheaper_certificate(P):
        if P in visited:return False
        visited.add(P)
        if P.bit_count()>=limit:return False
        cost,b=optimum(P,'expose')
        assert cost//(k+1)==target
        # If this plus observed count already reaches the proposed optimum,
        # no extension can be a smaller certificate.
        if P.bit_count()+cost%(k+1)>=limit:return False
        low,w=optimum(P,'flex')
        if low==target:
            cert=P|b
            assert cert.bit_count()<limit and optimum(cert,'reject')[0]==target
            return True
        # Each correct certificate extending P must hit this concrete path.
        assert low<target and w and not P&w
        while w:
            bit=w&-w;w^=bit
            if cheaper_certificate(P|bit):return True
        return False
    assert not cheaper_certificate(forced),('strictly cheaper record',case['i'])
    # Verify witness in the ORIGINAL tie order in addition to adjusted scores.
    sequence=receipt['methods']['path']['witness']
    actual=[]
    for (i,g),a in zip(case['rows'],sequence,strict=True):actual.append((g[a][0],-i))
    assert all(q>r for q,r in zip(actual,actual[1:]+[tuple(case['edge'])]))
    return [case['i'],limit,online,forced.bit_count(),len(visited)]
def main(label):
    name='oracle-input' if not label else 'holdout-oracle'
    cname='certificates' if not label else 'holdout-cert'
    cases=json.loads((R/(name+'.json')).read_text())
    v=json.loads((R/(cname+'.json')).read_text())
    out=[];start=time.monotonic()
    for row,a in zip(cases,v,strict=True):
        assert row['i']==a['i']
        out.append(audit(row,a))
        if len(out)%12==0:print(label,len(out),round(time.monotonic()-start,2),flush=True)
    name='independent-'+(label or 'first')
    (R/(name+'.json')).write_text(json.dumps(out,separators=(',',':'))+'\n')
    print(name,[sum(v)for v in zip(*out)],'max states',max(r[-1]for r in out))
if __name__=='__main__':
    for lbl in (sys.argv[1:] or ['first','second']):main('' if lbl=='first' else 'second')
