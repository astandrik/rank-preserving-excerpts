"""Join pinned precomputed matrices to the original benchmark's identical qrels."""
from pathlib import Path
import sys,struct,time,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from grid import BASE,np,pq,grid_size,dims
T=BASE/'v3';D=BASE.parent/'results'
def paths(key):
    return sorted(T.glob(key+'-*.parquet'))
def items(key,select=None):
    query=key=='queries'
    for f in paths(key):
        p=pq.ParquetFile(f)
        for batch in p.iter_batches(12,columns=(['query_id','language']if query else ['corpus_id','image'])+['emb'],use_threads=False):
            for i in range(batch.num_rows):
                idx=batch.column('query_id' if query else 'corpus_id')[i].as_py()
                if query and batch.column('language')[i].as_py()!='english':continue
                if select is not None and idx not in select:continue
                vals=batch.column('emb')[i].values
                v=vals.flatten().to_numpy().reshape(len(vals),128)
                b=v.astype(np.float32)
                assert np.array_equal(b,v)
                mask=np.any(b!=0,axis=1)
                assert mask.any() and mask[mask.argmax():].all()
                x=b[mask]
                assert np.min(np.linalg.norm(x,axis=1))>.95 and np.max(np.linalg.norm(x,axis=1))<1.05
                shape=dims(batch.column('image')[i]['bytes'].as_py()) if not query else None
                yield idx,x,shape
def read_rel(keys):
    mapping={k:j for j,k in enumerate(keys)}
    R={}
    for row in pq.read_table(paths('qrels')[0]).to_pylist():
        q=row['query_id']
        if q not in mapping:continue
        d=row['corpus_id'];key=(mapping[q],d)
        assert key not in R and row['score']in (1,2)
        group={}
        for x in row['bounding_boxes']:
            g=group.setdefault(x['annotator'],[])
            g.append([x[i]for i in ('y1','y2','x1','x2')])
        assert group
        R[key]=[row['score'],list(group.values())]
    return R
def cover(groups,H,W,h,w):
    rect=[]
    for a in groups:
        assert all(0<=u<v<=H and 0<=l<r<=W for u,v,l,r in a)
        rect.append([min(z[0]for z in a)*h//H,(max(z[1]for z in a)*h-1)//H,
                   min(z[2]for z in a)*w//W,(max(z[3]for z in a)*w-1)//W])
    return rect
def run():
    start=time.monotonic()
    q={i:v for i,v,_ in items('queries')};ids=sorted(q)
    assert len(ids)==215
    query=np.concatenate([q[i]for i in ids]).astype(np.float64)
    off=np.cumsum([0]+list(map(lambda i:len(q[i]),ids)))
    rel=read_rel(ids)
    present={}
    sup=np.full((215,1360),np.nan)
    check=np.full_like(sup,np.nan)
    stat=[]
    for j,v,(H,W) in items('corpus'):
        h,w=grid_size(H,W)
        if len(v)!=h*w+11:raise ValueError((j,H,W,h,w,len(v)))
        assert j not in present
        present[j]=(H,W,h,w)
        stat.append(np.concatenate((v[:10],v[-10:])))
        raw=(query@v.astype(np.float64).T).max(axis=1)
        sup[:,j]=np.add.reduceat(raw.astype(np.float32).astype(np.float64),off[:-1])
        check[:,j]=np.add.reduceat(raw,off[:-1])
        if len(present)%250==0:print(len(present),round(time.monotonic()-start,2),flush=True)
    assert np.isfinite(sup).all() and len(present)==1360
    axes=np.linalg.norm(np.mean(stat,axis=0),axis=1)
    print('layout',set(present.values()),axes.round(3),max(map(len,q.values())))
    for (_,d),(_,boxes)in rel.items():cover(boxes,*present[d])
    rank=np.argsort(-sup,axis=1,kind='stable')
    alt=np.argsort(-check,axis=1,kind='stable')
    np.save(T/'scores.npy',sup,allow_pickle=False)
    meta=dict(n_queries=len(q),n_docs=len(present),layout=sorted(set(present.values())),norms=axes.astype(float).tolist(),
              qrels=len(rel),largest_query=max(map(len,q.values())),disagree11=int(np.any(alt[:,:11]!=rank[:,:11],axis=1).sum()),pairs=[])
    for grade in (1,2):
        refs={(r,d)for (r,d),(s,_) in rel.items()if s==grade}
        got={(j,int(d))for j,order in enumerate(rank)for d in order[:10]if(j,int(d))in refs}
        meta['grade'+str(grade)]={'labels':len(refs),'top10':len(got),'queries':len({i for i,_ in refs}),'hit10':len({i for i,_ in got})}
    print('retrieved',meta['grade1'],meta['grade2'])
    selected=set(map(int,rank[:,:10].flatten()))
    with (T/'visual.bin').open('wb')as f,(T/'visual.dat').open('w')as g:
        f.write(b'MATRIX01'+struct.pack('<II',2150,48))
        for d,v,(H,W) in items('corpus',selected):
            h,w=grid_size(H,W)
            for i,j in np.argwhere(rank[:,:10]==d):
                other=int(rank[i,10])
                a=(q[ids[i]].astype(np.float64)@v.astype(np.float64).T).astype(np.float32)
                assert a.max(axis=1).astype(np.float64).sum()==sup[i,d] and len(a)<=128
                z=int(sup[i,d]*(1<<48));cut=int(sup[i,other]*(1<<48))
                assert z==sup[i,d]*2**48 and cut==sup[i,other]*2**48
                f.write(struct.pack('<6I3q',i,d,j,len(a),h,w,z,0,0))
                f.write(a[:,[0,1,2,3,-7,-6,-5,-4,-3,-2,-1]].max(axis=1).astype('<f4').tobytes())
                f.write(a[:,4:-7].astype('<f4').tobytes())
                grade,boxes=rel.get((i,d),[0,[]])
                covers=cover(boxes,H,W,h,w)
                print(i,d,j,other,cut,0,len(covers),*(v for rect in covers for v in rect),file=g)
                if grade:meta['pairs'].append([int(i),d,grade,H,W,boxes])
    (T/'visual.json').write_text(json.dumps(meta))
    with (T/'grades.dat').open('w')as out:
        for q,d,g,*_ in meta['pairs']:print(q,d,g,file=out)
    meta.pop('pairs')
    (D/'visual-base.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':run()
