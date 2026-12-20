"""Demonstrate exact offline certificate checking without model weights."""
import sys,json,random
from dataclasses import replace
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from certify import Menu,certify,verify
R=here.parent/'results/qa'
def run():
    for label,inputs,audit in [('first','oracle-input','certificates'),('second','holdout-oracle','holdout-cert')]:
        tables=json.loads((R/(inputs+'.json')).read_text())
        reference=json.loads((R/(audit+'.json')).read_text())
        n=q=reports=0
        for x,a in zip(tables,reference,strict=True):
            docs=x['rows'];menus=[Menu(d,arr[0][0],tuple(z[1] for z in arr))for d,arr in docs]
            z,neg=x['edge'];assert a['i']==x['i']
            for cap in (None,3*sum(v.costs[0]for v in menus)//5):
                seen=set()
                def answer(batch):
                    assert len({i for i,j in batch})==len(batch)
                    assert all(k not in seen for k in batch)
                    seen.update(batch)
                    return [docs[i][1][j][0]for i,j in batch]
                res=certify(menus,z,-neg,answer,cap)
                assert res.lower<=a['optimum']<=res.upper
                assert verify(menus,z,-neg,res,cap)
                assert not verify(menus,z,-neg,replace(res,upper=res.upper+1),cap)
                if cap is None:
                    assert res.upper==a['optimum'] and res.lower==a['optimum']
                    assert len(seen)==a['methods']['path']['calls']
                    if res.observed:assert not verify(menus,z,-neg,replace(res,observed=res.observed+res.observed[:1]))
                    n+=len(seen)
                else:
                    assert (res.status=='fits')==(a['optimum']<=cap)
                    q+=len(seen)
                reports+=1
        summary=json.loads((R/('audit-'+label+'.json')).read_text())
        assert n==summary['methods']['path']['calls'] and q==summary['cap_probes']
        print(label,reports,'certificates checked, optimum calls',n,'budget calls',q)
if __name__=='__main__':run()
