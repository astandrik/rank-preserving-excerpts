"""Cross-model check, in-place computation confined to the private experiment folder."""
from pathlib import Path
import numpy as np
import sys,time,json,subprocess
C=Path(__file__).resolve().parent
sys.path.insert(0,str(C))
import scialign as a, crop_input as pack
T=a.TARGET; D=T.parent/'results'
def run(tag,cap):
    a.DIR=T/tag
    for file in ['doc_ids.npy','queries_ids.npy','qrels.test.tsv']:
        assert (a.DIR/file).read_bytes()==(T/'sci'/file).read_bytes()
    a.align(cap,tag+'-')
    m=json.loads((D/(tag+'-alignment.json')).read_text())
    assert m['matched']==5183
    Q=a.inp('queries').reshape(9600,-1).astype(np.float64)
    assert (a.inp('query_lens')==32).all()
    V=a.inp('documents')
    assert Q.shape[1]==V.shape[1]==128
    lengths=a.inp('doclens');o=0
    z=np.empty((300,len(lengths)),np.int64)
    start=time.monotonic()
    for j,n in enumerate(lengths):
        v=V[o:o+n];o+=n
        p=(Q@v.astype(np.float64).T).max(axis=1).astype(np.float32).astype(np.float64)
        p*=2**48
        assert np.isfinite(p).all() and (np.rint(p)==p).all()
        z[:,j]=p.reshape(300,32).astype(np.int64).sum(axis=1)
        if j%1000==999:print(tag,j+1,round(time.monotonic()-start,2),flush=True)
    assert o==len(V)
    pub=np.loadtxt(a.DIR/'gt_top100.tsv').reshape(300,100,4)
    pp=pub[:,:,1].astype(int)
    order=np.argsort(-z,axis=1,kind='stable')
    error=np.abs(np.take_along_axis(z,pp,axis=1)/2**48-pub[:,:,3])
    got=dict(model=tag,top10_changes=int((pp[:,:10]!=order[:,:10]).any(1).sum()),
        top11_changes=int((pp[:,:11]!=order[:,:11]).any(1).sum()),max_score_delta=float(error.max()))
    print(got,flush=True)
    assert error.max()<0.0001
    (D/(tag+'-full.json')).write_text(json.dumps(got,indent=1)+'\n')
    np.save(T/(tag+'-full.npy'),z,allow_pickle=False)
    pack.text(tag+'-',z)
    path=T/(tag+'-crops.csv')
    with path.open('w')as f:
        subprocess.run([str(T/'crops'),str(T/(tag+'-text.bin')),str(T/(tag+'-text-crop.dat')),'text'],check=True,stdout=f)
    path.replace(D/(tag+'-crops.csv'))
if __name__=='__main__':
    for tag,l in [('v2',180),('bge',300)]:
        if len(sys.argv)==1 or tag in sys.argv[1:]:run(tag,l)
