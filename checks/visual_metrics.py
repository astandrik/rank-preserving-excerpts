"""Independent overlap checks in original image coordinates and direct evaluation of returned boxes."""
import json,sys
from pathlib import Path
import numpy as np
from fractions import Fraction
from collections import defaultdict
import struct
D=Path(__file__).resolve().parents[1]
T=D/'tmp';R=D/'results'
def union_area(b):
    if not b:return 0
    ys=sorted(set(y for box in b for y in box[:2]))
    area=0
    for y,y2 in zip(ys,ys[1:]):
        intervals=sorted((l,r)for t,e,l,r in b if t<=y and e>=y2)
        right=-1
        for a,z in intervals:
            area+=max(0,z-max(right,a))*(y2-y)
            right=max(right,z)
    return area
def fraction(box,groups,H,W,h,w):
    # Common integer scale h vertically and w horizontally keeps edges exact.
    t,b,l,r=box
    area=[]
    for annot in groups:
        rects=[(t0*h,b0*h,l0*w,r0*w)for t0,b0,l0,r0 in annot]
        cover=[]
        for y0,y1,x0,x1 in rects:
            a=max(y0,t*H);z=min(y1,(b+1)*H);c=max(x0,l*W);e=min(x1,(r+1)*W)
            if a<z and c<e:cover.append((a,z,c,e))
        area.append(union_area(cover)/union_area(rects))
    return max(area)
def validate(tag):
    vis=tag=='visual'
    name='visual-crops.csv' if vis else 'page-crops.csv'
    v=np.genfromtxt(R/name,delimiter=',',names=True,dtype=np.int64)
    v.sort(order=['q','rank'])
    nq=len(v)//10
    assert np.array_equal(v['q']*10+v['rank'],np.arange(nq*10))
    truth=np.load(T/('v3/scores.npy'if vis else 'unmasked.npy'),allow_pickle=False)
    rank=np.argsort(-truth,axis=1,kind='stable')
    assert np.array_equal(rank[:,:10],v['doc'].reshape(nq,10))
    groups={}
    if vis:
        d=json.loads((T/'v3/visual.json').read_text())
        groups={(i,j):(grade,H,W,g) for i,j,grade,H,W,g in d['pairs']}
    info=dict(queries=nq,base_positions=int((v['w']*v['h']).sum()),oracle=int(v['gold_order_size'].sum()))
    cases=defaultdict(list)
    pos={}
    with (T/('v3/visual.bin'if vis else 'top.bin')).open('rb')as f:
        assert struct.unpack('<8sII',f.read(16))==(b'MATRIX01',len(v),48)
        for _ in range(len(v)):
            q,i,j,m,h,w,base,*_=struct.unpack('<6I3q',f.read(48))
            a=np.fromfile(f,'<f4',m)
            score=np.fromfile(f,'<f4',m*h*w).reshape(m,h,w)
            r=v[q*10+j]
            assert rank[q,j]==i==r['doc']
            saved=[]
            for kind in ['set','order','same']:
                box=tuple(int(r[kind+'_'+x])for x in ('t','b','l','r'))
                t,b,l,z=box
                assert 0<=t<=b<h and 0<=l<=z<w
                s=np.maximum(a,np.max(score[:,t:b+1,l:z+1],axis=(1,2))).astype(float)*2**55
                assert np.array_equal(s,np.rint(s))
                key=(sum(map(int,s)),-i)
                assert key>(int(truth[q,rank[q,10]]*2**55),-int(rank[q,10]))
                if kind=='same':assert key[0]==base*128
                saved.append(key)
                if (q,i) in groups:
                    grade,H,W,ann=groups[q,i]
                    cov=fraction(box,ann,H,W,h,w)
                    mirror=fraction((h-1-b,h-1-t,w-1-z,w-1-l),ann,H,W,h,w)
                    assert (cov==1)==r[kind+'_hit']
                    cases[kind,grade].append((q,i,j,cov,mirror,(b+1-t)*(z+1-l)/(h*w)))
            pos[q,j]=saved
    assert all(pos[q,j-1][1]>pos[q,j][1] for q in range(nq)for j in range(1,10))
    for k in ['set','order','same']:
        arr=v[k+'_size'];z={'cells':int(arr.sum()),'ratio':float(arr.sum()/info['base_positions'])}
        for g in [1,2]:
            if not cases[k,g]:continue
            d=np.array(cases[k,g])
            x=d[:,3];y=d[:,4]
            z['grade'+str(g)]=dict(n=len(x),complete=int((x==1).sum()),none=int((x==0).sum()),
                mean=float(x.mean()),median=float(np.median(x)),mean_crop=float(d[:,5].mean()),
                mean_rotated=float(y.mean()),rotated_complete=int((y==1).sum()),
                most=int((x>=.90).sum()),over_half=int((x>=.50).sum()))
        info[k]=z
    (R/(tag+'-metrics.json')).write_text(json.dumps(info,indent=2)+'\n')
    print(tag,info)
if __name__=='__main__':validate('visual');validate('info')
