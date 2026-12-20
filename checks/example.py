"""Real matrix example for a data-only viewer. Retain numeric summaries and coordinates."""
import json,csv,struct
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parents[1];T=D/'tmp/v3';R=D/'results'
def main():
    selected={}
    with (R/'visual-policy.csv').open()as file:
        for a in csv.DictReader(file):
            if a['q']=='0':
                selected.setdefault(a['policy'],{})[int(a['rank'])]=list(map(int,[a[k]for k in ('doc','t','b','l','r')]))
    gold=next(t for t in json.loads((T/'visual.json').read_text())['pairs'] if t[0]==0 and t[1]==157)
    assert gold[:5]==[0,157,2,2200,1700] and len(gold[5])==len(gold[5][0])==1
    box=gold[5][0][0]
    z=np.load(T/'scores.npy',allow_pickle=False)[0]
    top=np.argsort(-z,kind='stable')
    assert top[0]==157
    records={}
    with (T/'visual.bin').open('rb')as f:
        tag,n,_=struct.unpack('<8sII',f.read(16))
        for i in range(n):
            q,d,j,m,h,w,*_=struct.unpack('<6I3q',f.read(48))
            if q!=0:
                f.seek(4*m*(1+h*w),1);continue
            b=np.fromfile(f,'<f4',m).astype(np.float64)
            a=np.fromfile(f,'<f4',m*h*w).reshape(m,h,w).astype(np.float64)
            records[j]=(a,b)
    out={}
    for k,pages in selected.items():
        scores=[];areas=[];key=(z[top[10]],-int(top[10]))
        for j in reversed(range(10)):
            d,t,b,l,r=pages[j]
            assert d==top[j]
            a,p=records[j]
            val=np.maximum(p,a[:,t:b+1,l:r+1].max(axis=(1,2))).sum()
            assert (val,-d)>key;key=(val,-d)
            scores.append(round(val,5));areas.append((b+1-t)*(r+1-l))
        out[k]=dict(crop=pages[0][1:],score=scores[::-1],cells=areas[::-1])
    a,p=records[0]
    hits=np.maximum(p[:,None,None],a).sum(axis=0)
    out=dict(gold=box,full=[round(z[d],5)for d in top[:11]],ids=top[:11].tolist(),floor=round(p.sum(),6),
      grid=hits.round(5).tolist(),arms=out)
    (R/'example.json').write_text(json.dumps(out,ensure_ascii=False,separators=(',',':'))+'\n')
    print(out['ids'],out['full'],out['floor'],out['arms']['order'])
if __name__=='__main__':main()
