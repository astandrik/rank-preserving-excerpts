"""Re-evaluate a changed model input with the same encoder. Other paragraph scores stay fixed."""
import sys,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
def main():
    setup()
    plans=take(O/'choices.json');Tdata=take(O/'ready.json');docs=Tdata["docs"]
    q=np.load(O/'queries.npy',allow_pickle=False)
    A=np.load(O/'scores.npy',allow_pickle=False)
    ids=token('retrieve');skip=set(Tdata['skip'])
    modes=['full','minimum','protect','matched']
    entries=[row for row in plans if row['qid']%12==0]
    assert len(entries)==48 and {r['article']for r in entries}==set(range(48))
    ks=sorted({(row['qid'],d,l,r) for row in entries for key in modes for d,l,r,*_ in row['arms'][key]['positions']})
    content=[ids.encode(span(docs[d],l,r),add_special_tokens=False).ids for _,d,l,r in ks]
    E=encoder('retrieve');detailed={}
    for off in range(0,len(ks),128):
        batch=content[off:off+128]
        vec=infer(E,batch,'d')
        for k,z,v in zip(ks[off:off+128],batch,vec,strict=True):
            i=k[0]
            grid=(q[i].astype(np.float64)@remove_skip(z,v,skip).astype(np.float64).T).astype(np.float32)
            detailed[k]=grid.max(axis=1).astype(np.float64).sum()
    results=[]
    for line in entries:
        i=line['qid'];order=np.argsort(-A[i],kind='stable')[:10]
        for k in modes:
            s=A[i]/2**48
            b=s.copy();p=line['arms'][k]['positions']
            for d,l,r,j,c in p:
                assert d==order[j]
                b[d]=detailed[i,d,l,r]
            rank=np.argsort(-b,kind='stable')[:10]
            results.append([i,line['article'],int(line['feasible']),k,int(order[0]==rank[0]),len(set(order)&set(rank)),int(np.array_equal(order,rank)),float(abs(s-b).max())])
    with (R/'context.csv').open('w')as f:
        w=csv.writer(f);w.writerow(['i','article','feasible','mode','same1','kept','ordered','largest_delta']);w.writerows(results)
    print('rows',len(results),'unique',len(ks))
    for k in modes:
        t=[x for x in results if x[3]==k and (x[2]or k in ('minimum','full'))]
        print(k,len(t),sum(x[6]for x in t),sum(x[5]for x in t))
if __name__=='__main__':main()
