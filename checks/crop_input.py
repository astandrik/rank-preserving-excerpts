from pathlib import Path
import numpy as np, json,struct
D=Path(__file__).resolve().parents[1]
T=D/'tmp'
def array(name,folder='sci'):return np.load(T/folder/(name+'.npy'),allow_pickle=False,mmap_mode='r')
def write_metadata(f,q,doc,j,alt,cut,units,gold):
    f.write(' '.join(map(str,[q,doc,j,alt,int(cut),len(units),*units,len(gold),*(x for span in gold for x in span)]))+'\n')
def text(tag="",z=None):
    folder=tag.removesuffix('-') or 'sci'
    lens=array('doclens',folder);offset=np.cumsum([0]+lens.tolist())
    ids=array('token_ids',folder)
    v=array('documents',folder);Q=array('queries',folder).astype(np.float64)
    meta=json.loads((T/(tag+'alignment.json')).read_text())
    assert all(meta['bounds'])
    gold={(q,d):spans for q,d,spans in meta['gold'] if spans}
    if z is None:z=np.load(T/'textwin.npy',mmap_mode='r',allow_pickle=False)[:,:,0,0].T
    assert z.shape==(300,5183)
    order=np.argsort(-z,axis=1,kind='stable')
    ok=0
    with (T/(tag+'text.bin')).open('wb')as f,(T/(tag+'text-crop.dat')).open('w')as info:
        f.write(b'MATRIX01'+struct.pack('<II',3000,48))
        for q,row in enumerate(order):
            alt=row[10];cut=z[q,alt]
            for j,d in enumerate(row[:10]):
                part=slice(offset[d],offset[d+1])
                head=1 if tag=='bge-' else 2
                assert ids[part][:head].tolist()==[101,2][:head] and ids[part][-1]==102
                a=(Q[q]@v[part].astype(np.float64).T).astype(np.float32)
                n=a.shape[1]-1-head
                assert a.shape[0]==32 and n==meta['bounds'][d][-1]
                perm=a[:,list(range(head))+[-1]].max(axis=1)
                assert np.float64(a.max(axis=1)).sum()*(2**48)==z[q,d]
                f.write(struct.pack('<6I3q',q,d,j,32,1,n,z[q,d],0,0))
                f.write(perm.astype('<f4').tobytes())
                f.write(a[:,head:-1].astype('<f4').tobytes())
                write_metadata(info,q,d,j,alt,cut,meta['bounds'][d],gold.get((q,d),[]))
                ok+=int((q,d)in gold)
    print('retrieved visible evidence pairs',ok)
def image():
    meta=json.loads((T/'meta.json').read_text())
    z=np.load(T/'unmasked.npy',allow_pickle=False)
    with (T/'top-crop.dat').open('w')as info:
        for q,d,j,alt,*_ in meta:write_metadata(info,q,d,j,alt,z[q,alt]*2**48,[],[])
if __name__=='__main__':text();image()
