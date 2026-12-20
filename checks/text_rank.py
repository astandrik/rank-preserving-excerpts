import sys,json,ctypes as C,time,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parents[1]
T=D/'tmp'
A=T/'sci'
def load(k):
    return np.load(A/(k+'.npy'),allow_pickle=False,mmap_mode='r')
def main():
    Q=load('queries').reshape(9600,96).astype(np.float64)
    assert (load('query_lens')==32).all() and np.isfinite(Q).all()
    docs=load('documents')
    lens=load('doclens')
    assert (lens.min(),lens.max(),len(lens),int(lens.sum()))==(50,290,5183,len(docs))
    f=C.CDLL(str(T/'tokens.dylib'))
    arr=lambda t:np.ctypeslib.ndpointer(dtype=t,flags=('C_CONTIGUOUS','ALIGNED'))
    f.text_scores.argtypes=[C.c_int,C.c_int,C.c_int,arr('float32'),arr('int64'),C.c_int]
    f.text_scores.restype=C.c_int
    target=T/'textwin.npy'
    out=np.lib.format.open_memmap(target,dtype='int64',mode='r+'if target.exists()else'w+',shape=(5183,300,2,6))
    start=time.monotonic();o=0
    for j,n in enumerate(lens):
        a=docs[o:o+n];o+=n
        if (out[j,:,:,4]>0).all():continue
        z=np.zeros((300,2,6),dtype=np.int64)
        raw=(Q@a.astype(np.float64).T).astype(np.float32)
        if f.text_scores(300,32,n,raw,z,int(j%67==0)):raise ValueError(j)
        out[j]=z
        if j in (0,9,99) or j%500==499:out.flush();print(j+1,round(time.monotonic()-start,2))
    out.flush()
    print("cells",out[:,:,:,4].sum(),"elapsed",round(time.monotonic()-start,3))
def evaluate():
    data=np.load(T/'textwin.npy',allow_pickle=False)
    assert data.shape==(5183,300,2,6) and (data[:,:,:,4]>0).all()
    Q={q:i for i,q in enumerate(load('queries_ids'))};docs={d:i for i,d in enumerate(load('doc_ids'))}
    labels=[set()for _ in range(300)]
    for line in (A/'qrels.test.tsv').read_text().splitlines():
        q,_,d,relevance=line.split()
        if int(relevance)>0:labels[Q[q]].add(docs[d])
    assert all(labels)
    published=np.loadtxt(A/'gt_top100.tsv').reshape(300,100,4)
    def rank(M):return np.argsort(-M,axis=1,kind="stable")
    def quality(order):
        top=order[:,:10]
        return {k:[int(sum(any(x in labels[q]for x in a[:k])for q,a in enumerate(top))),
          float(np.mean([len(labels[q]&set(a[:k]))/len(labels[q])for q,a in enumerate(top)]))] for k in (1,5,10)}
    stats={}
    for i,f in enumerate((2,4)):
        whole,truth,up,offset,count,evt=data[:,:,i,:].transpose(2,1,0)
        assert ((truth<=up)&(up<=whole)).all()
        scan=rank(whole);pos=np.argsort(scan,axis=1)
        ref=rank(truth);top=ref[:,:10]
        q=np.arange(300)
        base_shift=np.count_nonzero((scan[:,:10]!=published[:,:10,1]).any(1))
        delta=np.max(np.abs(np.take_along_axis(whole,published[:,:,1].astype(int),axis=1)/2**48-published[:,:,3]))
        result={'shape_div':f,'windows':int(count.sum()),'whole':quality(scan),'localized':quality(ref),
          'top1_different':int((ref[:,0]!=scan[:,0]).sum()),'changes_from_published_top10':int(base_shift),
          'largest_public_score_error':float(delta),'fixed':{},'refine':{},'row_events':int(evt.sum())}
        for t in [10,50,100,200]:
            a=np.take_along_axis(pos,top,axis=1)<t
            result["fixed"][t]=[float(a.mean()),int(a.all(axis=1).sum())]
        for kind,Z in [('base',whole),('info',up)]:
            cut=top[:,-1]
            mask=(Z>truth[q,cut,None])|((Z==truth[q,cut,None])&(np.arange(Z.shape[1])[None,:]<=cut[:,None]))
            work=mask.sum(axis=1)
            seen=0
            for row,ids in enumerate(rank(Z)):
                leaders=[]
                for doc in ids:
                    if len(leaders)==10 and (-int(Z[row,doc]),doc)>=leaders[-1]:break
                    seen+=1
                    leaders.append((-int(truth[row,doc]),doc));leaders.sort();leaders=leaders[:10]
                assert list(top[row])==[z[1]for z in leaders]
            assert seen==work.sum()
            result["refine"][kind]=dict(n=seen,mean=float(work.mean()),median=float(np.median(work)),p95=float(np.quantile(work,.95)),maximum=int(work.max()))
        stats[f]=result;print(json.dumps(result))
    with (T/'textwin.npy').open('rb') as file:stats['sha256']=hashlib.file_digest(file,'sha256').hexdigest()
    (D/'results/text.json').write_text(json.dumps(stats,indent=1)+'\n')
if __name__=='__main__':
    if '--evaluate'not in sys.argv:main()
    evaluate()
