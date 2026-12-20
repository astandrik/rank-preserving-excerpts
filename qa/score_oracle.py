"""Offline assessor. Evaluate every proper crop once per distinct document-interval.
Only anonymized prices, ranks and scores for the 48-question comparison are stored.
"""
import sys,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
def run():
    setup()
    meta=take(O/'ready.json');plans=take(O/'choices.json')[::12];skip=set(meta['skip'])
    assert len(plans)==48
    qv=np.load(O/'queries.npy',allow_pickle=False).astype(np.float64)
    scores=np.load(O/'scores.npy',allow_pickle=False)
    docs=meta['docs'];qa=collections.defaultdict(list)
    entries=[]
    for j,row in enumerate(plans):
        i=row['qid']; out=[]
        for rank,(d,a,b,_,c)in enumerate(row['arms']['full']['positions']):
            doc=docs[d];assert a==0 and b==len(doc['units'])-1
            rec=[int(scores[i,d]),c,0,b]
            bucket=[rec];out.append([d,bucket])
            for l in range(b+1):
                for r in range(l,b+1):
                    if (l,r)==(0,b):continue
                    z=[None,sum(t[3]for t in doc['units'][l:r+1]),l,r]
                    bucket.append(z);qa[d,l,r].append((i,z))
        entries.append(dict(i=i,edge=[row['edge'][0]//128,row['edge'][1]],rows=out))
    seq=sorted(qa);tok=token('retrieve');rt=encoder('retrieve')
    check=O/'oracle-intervals.jsonl';base=0
    if check.exists():
        for line in check.read_text().splitlines():
            k,*arr=json.loads(line);assert seq[base]==tuple(k)
            for (i,z),s in zip(qa[seq[base]],arr,strict=True):z[0]=s
            base+=1
    print('candidates',len(seq),sum(map(len,qa.values())),base,flush=True)
    start=time.monotonic()
    with check.open('a')as f:
        for k,(d,l,r) in enumerate(seq[base:],base):
            doc=docs[d];s=span(doc,l,r)
            ids=tok.encode(s,add_special_tokens=False).ids
            assert len(ids)==sum(t[2]for t in doc['units'][l:r+1])<=297
            v=remove_skip(ids,infer(rt,[ids],'d',batch=1)[0],skip).astype(np.float64)
            records=[]
            for i,o in qa[d,l,r]:
                z=(qv[i]@v.T).max(axis=1).astype(np.float32).astype(np.float64)*2**48
                assert np.isfinite(z).all() and (np.rint(z)==z).all()
                o[0]=int(z.astype(np.int64).sum());records.append(o[0])
            f.write(json.dumps([[d,l,r],*records])+'\n')
            if k%100==99:f.flush()
            if k%500==499:print(k+1,round(time.monotonic()-start,2),flush=True)
    assert all(z[0]is not None for row in entries for d,opts in row['rows']for z in opts)
    dest=R/'oracle-input.json'
    dest.write_text(json.dumps(entries,separators=(',',':'))+'\n')
    print('done',len(entries),hashlib.sha256(dest.read_bytes()).hexdigest(),round(time.monotonic()-start,2))
if __name__=='__main__':run()
