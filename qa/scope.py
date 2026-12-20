"""Scope diagnostics about wordpiece sequences, truncation and reuse."""
from pathlib import Path
import hashlib,json,collections,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
def diag():
    data=take(O/'ready.json');plans=take(O/'choices.json');docs=data['docs']
    info={}
    for idx,split in [(0,'first'),(1,'second')]:
        trace=plans[idx::12];qual=0;total=0;seen=set();texts=set();dup=0
        maximum=0;whole=0
        for p in trace:
            unique=set()
            for d,l,r,*_ in p['arms']['full']['positions']:
                doc=docs[d];maximum=max(maximum,len(doc['units']))
                cut=np.cumsum([0]+[x[2]for x in doc['units']])
                for a in range(r+1):
                    for b in range(a,r+1):
                        vec=tuple(doc['ids'][cut[a]:cut[b+1]])
                        dup+=int(vec in unique)
                        unique.add(vec)
                        if a==0 and b==r:whole+=1;continue
                        total+=1;seen.add((d,a,b));texts.add(vec)
            qual+=int(p['feasible'])
        info[split]=dict(n=len(trace),unique_doc_position=len(seen),unique_ids=len(texts),duplicate_score_inputs_within_query=dup,counts=total,full=whole,
                         max_units=maximum,feasible=qual)
    raw,qs=loadraw()
    hits=[i for i,r in enumerate(data["tasks"])if all(raw[r['source']][a['answer_start']:a['answer_start']+len(a['text'])]==a['text']for a in r['answers'])]
    info['span_alignment']=len(hits)
    info['max_units']=max(len(doc['units'])for doc in docs)
    info['reader_gold_available']=sum(any(a['answer_start']+len(a['text'])<=len(docs[q["source"]]['text'])for a in q['answers'])for q in qs)
    value(R/'scope.json',info);print(info)
if __name__=='__main__':diag()
