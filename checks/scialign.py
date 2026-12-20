"""Match public SciFact embedding positions and annotated evidence. No document content output."""
from pathlib import Path
import tarfile,string,sys,json
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fetch_sci import download,URL,TARGET
DIR=TARGET/'sci'
files=[
(URL+'token_ids.npy','token_ids.npy',4885680,'55fc64c584590a7d71b093402a33a685362580249f2fff2a1279fc68a3262caa'),
('https://huggingface.co/lightonai/answerai-colbert-small-v1/resolve/e507cd12947a2b4b52201d150967df3c19a90590/tokenizer.json','tokenizer.json',712014,'ce400e8a8586c746529d5c444ddab7e129f7d4dc49b96115d264b604676849ae'),
('https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz','raw.tar.gz',3115079,'11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be')]
def check():
    for url,n,l,h in files:download(url,DIR/n,l,h)
def raw_corpus():
    with tarfile.open(TARGET/'sci'/'raw.tar.gz','r:gz')as f:
        corp={str(s['doc_id']):s for s in map(json.loads,f.extractfile('data/corpus.jsonl'))}
        dev={str(s['id']):s for s in map(json.loads,f.extractfile('data/claims_dev.jsonl'))}
    return corp,dev
def inp(name):
    return np.load(DIR/(name+'.npy'),allow_pickle=False)
def tokenize(components,model,skip,limit=300,marker=True):
    # Keep a sentence label for every lexical token. Title is label zero.
    pieces=[];labels=[]
    for j,text in enumerate(components):
        tokens=model.encode(text,add_special_tokens=False).ids
        labels.extend([j]*len(tokens));pieces.extend(tokens)
    kept=[(x,y)for x,y in zip(pieces[:limit-2-int(marker)],labels[:limit-2-int(marker)]) if x not in skip]
    allkept=[y for x,y in zip(pieces,labels) if x not in skip]
    return ([101,2] if marker else [101])+[x for x,y in kept]+[102],[y for x,y in kept],allkept
def align(limit=300,tag=''):
    model=Tokenizer.from_file(str(TARGET/'sci'/'tokenizer.json'))
    model.no_truncation();model.no_padding()
    skip={model.token_to_id(c)for c in string.punctuation};assert len(skip)==32
    corp,dev=raw_corpus()
    keys=inp('doc_ids'); qs=inp('queries_ids');tok=inp('token_ids');length=inp('doclens')
    assert len(set(keys))==5183 and len(set(qs))==300
    pos={d:i for i,d in enumerate(keys)}
    refs={(q,d)for q,_,d,rel in (line.split()for line in (DIR/'qrels.test.tsv').read_text().splitlines()) if int(rel)>0}
    gold={(q,d) for q,s in dev.items()if q in set(qs)for d in s['evidence'] if s['evidence'][d]}
    print('dev,corpus,labels,gold,intersection',len(dev),len(corp),len(refs),len(gold),len(refs&gold))
    locs=[];wrong=[];off=0
    for j,d in enumerate(keys):
        s=corp[d];n=int(length[j])
        expected=tok[off:off+n].tolist();off+=n
        ids,units,allunits=tokenize([s['title']]+s['abstract'],model,skip,limit,tag!='bge-')
        if ids!=expected:
            dif=next((k for k,(a,b)in enumerate(zip(ids,expected)) if a!=b),min(len(expected),len(ids)))
            wrong.append((j,len(ids),len(expected),dif))
            locs.append(None)
            continue
        boundaries=[0]+[i for i in range(1,len(units))if units[i]!=units[i-1]]+[len(units)]
        locs.append([units,allunits,boundaries])
    print('matched',len(keys)-len(wrong),'other lengths and first mismatch only',wrong[:5])
    anchors=[];sets_by_pair=[]
    for iq,q in enumerate(qs):
        for d,sets in dev[q]['evidence'].items():
            if (q,d)not in refs:continue
            row=locs[pos[d]]
            if not row:continue
            units,allunits,_=row
            goldspans=[];exact=[]
            for e in sets:
                want={k+1 for k in e['sentences']}
                allpos=[k for k,u in enumerate(allunits)if u in want]
                if not allpos or max(allpos)>=len(units) or not want<=set(units):continue
                exact.append(allpos)
                goldspans.append([min(allpos),max(allpos)])
            sets_by_pair.append([iq,pos[d],exact])
            anchors.append([iq,pos[d],goldspans])
    print('ref rows aligned',len(anchors),'fully represented',sum(bool(a[2])for a in anchors))
    metadata={'matched':len(keys)-len(wrong),'n_docs':len(keys),'dev':len(dev),'qrels':len(refs),'with_gold':len(gold&refs),'aligned':len(anchors),'visible':sum(bool(a[2])for a in anchors)}
    (TARGET.parent/'results'/(tag+'alignment.json')).write_text(json.dumps(metadata,indent=1)+'\n')
    (TARGET/(tag+'alignment.json')).write_text(json.dumps({'bounds':[u[2]if u else None for u in locs],'gold':anchors,'position_sets':sets_by_pair}))
if __name__=='__main__':check();align()
