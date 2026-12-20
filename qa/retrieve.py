import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
setup();clock=time.monotonic()
docs,tasks=loadraw();bert=token('retrieve');read=token('read')
stats=dict(trimmed=0,question_trim=0,reader_trim=0)
docs=[form(x,bert,read,stats)for x in docs]
print('units',max(len(x['units'])for x in docs),stats,flush=True)
for r in tasks:
    q=bert.encode(r["question"],add_special_tokens=False).ids
    r['ids']=q[:29]
    u=read.encode(r['question'],add_special_tokens=False).ids
    r['read_ids']=u[:64]
    stats['question_trim']+=int(len(q)>29)
    stats['reader_trim']+=int(len(u)>64)
skip={bert.token_to_id(c)for c in string.punctuation}
assert None not in skip and len(skip)==32
value(O/'ready.json',dict(docs=docs,tasks=tasks,skip=sorted(skip)))
rt=encoder('retrieve')
vec=infer(rt,[x['ids'] for x in tasks],'q')
Q=np.stack(vec)
np.save(O/'queries.npy',Q,allow_pickle=False)
print("query embeddings",Q.shape,round(time.monotonic()-clock,2),flush=True)
V=[]
for j in range(0,len(docs),128):
    V.extend(infer(rt,[x['ids']for x in docs[j:j+128]],'d'))
    print('retrieved inputs',len(V),round(time.monotonic()-clock,2),flush=True)
np.save(O/'docs.npy',np.concatenate(V),allow_pickle=False)
print('ranking',round(time.monotonic()-clock,2),flush=True)
z=fullscores(vec,V,skip,docs);np.save(O/'scores.npy',z,allow_pickle=False)
rank=np.argsort(-z,axis=1,kind='stable')
stats['source_top1']=sum(int(rank[j,0]==q['source'])for j,q in enumerate(tasks))
stats['source_top10']=sum(int(q['source']in rank[j,:10])for j,q in enumerate(tasks))
stats['source_visible']=sum(any(a['answer_start']+len(a['text'])<=len(docs[q['source']]['text'])for a in q['answers'])for q in tasks)
stats['ordered_hash']=hashlib.sha256(rank[:,:11].astype('<i4').tobytes()).hexdigest()
stats['reader_context_sum']=sum(docs[d]['read'] for rr in rank[:,:10]for d in rr)
stats['n_questions']=len(tasks)
stats['items']=len(docs)
stats['n_tokens']=sum(map(len,V))
stats['scores_shape']=list(z.shape)
value(R/'retrieval.json',stats)
print(stats,round(time.monotonic()-clock,3),flush=True)
