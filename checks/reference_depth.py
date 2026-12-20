"""External rank agreement at and beyond the decision boundary."""
from pathlib import Path
import numpy as np,json
D=Path(__file__).resolve().parents[1]
T=D/'tmp'
out={}
for s in ('sci','v2','bge'):
    v=np.load(T/'textwin.npy',mmap_mode='r',allow_pickle=False)[:,:,0,0].T if s=='sci'else np.load(T/(s+'-full.npy'),allow_pickle=False)
    p=np.loadtxt(T/s/'gt_top100.tsv').reshape(300,100,4)
    assert (p[:,:,0]==np.arange(300)[:,None]).all() and(p[:,:,2]==np.arange(1,101)[None,:]).all()
    order=np.argsort(-v,kind='stable',axis=1)
    count={m:int(np.any(order[:,:m]!=p[:,:m,1],axis=1).sum())for m in (1,10,11,100)}
    assert count[11]==0
    out[s]=count
print(out)
(D/'results/reference-depth.json').write_text(json.dumps(out,indent=1)+'\n')
