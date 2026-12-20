"""Map public ColQwen2.5 token embeddings to spatial cells using verified non-padding counts."""
from pathlib import Path
import math, struct
import numpy as np
import pyarrow.parquet as pq
BASE=Path(__file__).resolve().parents[1]/'tmp'
def dims(b):
    if b.startswith(b'\x89PNG\r\n\x1a\n'):
        w,h=struct.unpack('>II',b[16:24])
        return h,w
    if not b.startswith(b'\xff\xd8'):raise ValueError('unsupported format')
    p=2
    while p<len(b)-7:
        if b[p]!=255:raise ValueError("JPEG structure")
        while b[p]==255:p+=1
        k=b[p];p+=1
        if k in (192,193,194,195,197,198,199,201,202,203,205,206,207):return struct.unpack('>HH',b[p+3:p+7])
        n=int.from_bytes(b[p:p+2],'big')
        if n<2:raise ValueError("invalid JPEG")
        p+=n
    raise ValueError('no frame')
def grid_size(h,w):
    M=602112
    a,b=round(h/28),round(w/28)
    if a*b*784>M:
        r=math.sqrt(h*w/M)
        return max(1,math.floor(h/r/28)),max(1,math.floor(w/r/28))
    if a*b*784<3136:
        r=math.sqrt(3136/(h*w))
        return math.ceil(h*r/28),math.ceil(w*r/28)
    return a,b
def iterate(tag):
    isdoc=tag=='corpus'
    col='corpus-id' if isdoc else 'query-id'
    p=pq.ParquetFile(BASE/(tag+'.parquet'))
    for batch in p.iter_batches(batch_size=12,columns=[col,'embeddings']+(['image'] if isdoc else []),use_threads=False):
        for i in range(batch.num_rows):
            name=batch.column(col)[i].as_py()
            flat=batch.column('embeddings')[i].values
            v=flat.flatten().to_numpy().reshape(len(flat),128)
            v32=v.astype(np.float32)
            assert np.array_equal(v,v32)
            good=(v32!=0).any(axis=1)
            assert good.any() and np.all(good[good.argmax():])
            v=v32[good]
            size=dims(batch.column('image')[i]['bytes'].as_py()) if isdoc else None
            yield name,v,grid_size(*size) if size else None,len(v32)-len(v)
def qrels():
    ret={}
    for z in pq.read_table(BASE/'qrels.parquet',use_threads=False).to_pylist():
        if z['score']>0:ret.setdefault(z['query-id'],set()).add(z['corpus-id'])
    return ret
if __name__=='__main__':
    from collections import Counter
    for tag in ('queries','corpus'):
        n=0;pad=0;shapes=Counter();extra=Counter();cnt=0
        norms=[1.,1.];avg=[];seen=set()
        for id_,v,shape,skip in iterate(tag):
            assert id_ not in seen
            seen.add(id_)
            n+=len(v);cnt+=1;pad+=skip
            norms=[min(norms[0],np.linalg.norm(v,axis=1).min().item()),max(norms[1],np.linalg.norm(v,axis=1).max().item())]
            if shape:
                shapes[shape]+=1;extra[len(v)-math.prod(shape)]+=1
                avg.append(np.concatenate((v[:10],v[-10:])))
        print(tag,dict(rows=cnt,vectors=n,padding=pad,range=norms,distinct_shapes=len(shapes),top_shapes=shapes.most_common(5),extras=extra))
        if avg:print("positional concentration",np.linalg.norm(np.mean(avg,axis=0),axis=1).round(3))
    gt=qrels()
    print('labels',len(gt),sum(map(len,gt.values())))
