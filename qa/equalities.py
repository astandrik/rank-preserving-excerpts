"""Test duplicate classes against every known full document, not just the ten hits."""
from pathlib import Path
import sys,json,collections,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import take,O,R,value
from certificates import check
def main():
    # Known full-score equivalence class. In the unrestricted model, changing
    # the unknown score from 1 to 2 allows a strictly cheaper chain.
    ids=[2,1];V=[[(2,2,0),(1,1,1)],[(1,1,0)]]
    assert check(ids,V,(0,-3),set())==(2,3)
    assert check(ids,V,(0,-3),{(0,1)})==(3,3)
    d=take(O/'ready.json')['docs']
    known={tuple(t['ids'])for t in d}
    report={'n_full':len(d),'distinct_full':len(known),'counterexample':[1,0]}
    for name,target in [('first','oracle-input'),('second','holdout-oracle')]:
        cases=take(R/(target+'.json'))
        repeated=anchored=paid=0
        for q in cases:
            groups=collections.defaultdict(list)
            for doc,g in q['rows']:
                r=d[doc];c=np.cumsum([0]+[u[2]for u in r['units']])
                for score,price,l,t in g[1:]:
                    ids=tuple(r['ids'][c[l]:c[t+1]])
                    groups[ids].append(score)
                    paid+=1
            for ids,vs in groups.items():
                if ids in known:anchored+=len(vs)
                else:
                    repeated+=len(vs)-1
                    assert len(set(vs))==1
        report[name]={'proper':paid,'repeated_excluding_known':repeated,'proper_matching_full':anchored,
                      'additive_limit':2*repeated+anchored}
    value(R/'equalities.json',report)
    print(report)
if __name__=='__main__':main()
