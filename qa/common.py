"""Pinned offline inference and static QA inputs. Text and model files stay under tmp."""
from pathlib import Path
import os,json,hashlib,re,string,sys,time,itertools
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'tmp';O=T/'qa';R=ROOT/'results'/'qa'
for k in ['OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS']:os.environ[k]='1'
from tokenizers import Tokenizer
import numpy as np,onnxruntime as ort
def setup():
    O.mkdir(exist_ok=True,parents=True);R.mkdir(exist_ok=True,parents=True)
    for line in (ROOT/'qa/plan.sha256').read_text().splitlines():
        h,f=line.split('  ');assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h
def value(p,x):
    p.write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
def take(p):return json.loads(p.read_text())
def token(t):
    a=Tokenizer.from_file(str(T/t/'tokenizer.json'));a.no_padding();a.no_truncation()
    assert a.token_to_id('[CLS]')==101 and a.token_to_id('[SEP]')==102
    return a
def encoder(tag,threads=4):
    cfg=ort.SessionOptions()
    cfg.intra_op_num_threads=threads;cfg.inter_op_num_threads=1
    cfg.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    cfg.add_session_config_entry('session.intra_op.allow_spinning','0')
    cfg.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    w=(T/tag/'model.onnx').read_bytes()
    ref=take(ROOT/'qa/models.json')[tag]['files']
    assert hashlib.sha256(w).hexdigest()==ref[(''if tag=='retrieve'else'onnx/')+'model.onnx'][1]
    return ort.InferenceSession(w,cfg,providers=['CPUExecutionProvider'])
def form(raw,ret,reader,stats):
    def pieces(s):
        return ret.encode(s,add_special_tokens=False),reader.encode(s,add_special_tokens=False)
    text=raw.rstrip()
    v,z=pieces(text)
    if len(v.ids)>297 or len(z.ids)>400:
        stats['trimmed']+=1
        ends=[m.end() for m in re.finditer(r'\S+',text)]
        l,r=0,len(ends)
        while l<r:
            k=(l+r)//2
            p,q=pieces(text[:ends[k]])
            if len(p.ids)<=297 and len(q.ids)<=400:l=k+1
            else:r=k
        assert l>0
        text=text[:ends[l-1]];v,z=pieces(text)
    unit=[];idx=0
    for m in re.finditer(r'(?<=[.!?])\s+(?=\S)',text):
        unit.append((idx,m.start()));idx=m.end()
    unit.append((idx,len(text)))
    # Preserve separators inside a span. Each boundary follows whitespace, so
    # tokenizing a consecutive subsequence gives the same lexical token IDs.
    units=[]
    for a,b in unit:
        if not text[a:b].strip():continue
        n=len(ret.encode(text[a:b],add_special_tokens=False).ids)
        w=len(reader.encode(text[a:b],add_special_tokens=False).ids)
        if not (n>0 and w>0):raise ValueError("empty unit")
        units.append([a,b,n,w])
    assert sum(u[2]for u in units)==len(v.ids) and sum(u[3]for u in units)==len(z.ids)
    return dict(text=text,units=units,ids=v.ids,read=len(z.ids))
def loadraw():
    data=take(T/'squad.json')['data']
    docs=[];tasks=[];picked=set()
    for t,article in enumerate(data):
        allq=[]
        for p in article['paragraphs']:
            d=len(docs);docs.append(p['context'])
            for x in p['qas']:
                allq.append((hashlib.sha256(x['id'].encode()).digest(),d,x))
        selected=0
        for _,d,x in sorted(allq):
            if d in picked:continue
            selected+=1;picked.add(d)
            tasks.append(dict(article=t,question=x['question'],source=d,id=x['id'],answers=x['answers']))
            if selected==12:break
        assert selected==12
    assert len(docs)==2067 and len(tasks)==576
    return docs,tasks
def span(doc,u,v):
    return doc['text'][doc['units'][u][0]:doc['units'][v][1]]
def infer(ret,ids,kind,batch=12):
    # Inputs are literal content ids. Use an explicit zero attention mask
    # on expansion positions and no padding vectors as document evidence.
    ready=[None]*len(ids)
    order=sorted(range(len(ids)),key=lambda j:len(ids[j]))
    for l in range(0,len(ids),batch):
        rows=order[l:l+batch]
        dim=32 if kind=='q' else max(len(ids[j])for j in rows)+3
        assert dim<=300
        X=np.full((len(rows),dim),103,np.int64);mask=np.zeros_like(X)
        for i,j in enumerate(rows):
            z=[101,1 if kind=='q'else 2,*ids[j],102]
            X[i,:len(z)]=z;mask[i,:len(z)]=1
        a=ret.run(None,dict(input_ids=X,attention_mask=mask,token_type_ids=np.zeros_like(X)))[0]
        for i,j in enumerate(rows):
            z=a[i,:32 if kind=='q' else len(ids[j])+3].copy()
            assert z.shape[1]==96 and np.isfinite(z).all() and np.max(np.abs(np.linalg.norm(z,axis=1)-1))<1e-5
            ready[j]=z
    return ready
def remove_skip(ids,v,skip):
    keep=np.array([True,True]+[s not in skip for s in ids]+[True])
    return v[keep]
def fullscores(qmatrix,d,skip,items):
    out=np.empty((len(qmatrix),len(items)),dtype=np.int64)
    q=np.concatenate(qmatrix).astype(np.float64)
    for j,(vec,doc)in enumerate(zip(d,items,strict=True)):
        z=remove_skip(doc['ids'],vec,skip)
        s=(q@z.astype(np.float64).T).max(axis=1).astype(np.float32).astype(float)*2**48
        assert np.isfinite(s).all() and np.equal(s,np.rint(s)).all()
        out[:,j]=s.astype(np.int64).reshape(-1,32).sum(axis=1)
    return out
def eval_metrics(raw_answers,pred):
    def tok(s):
        x=''.join(c for c in s.lower() if c not in string.punctuation)
        return re.sub(r'\b(a|an|the)\b',' ',x).split()
    from collections import Counter
    out=[0.,0.]
    a=tok(pred)
    for s in raw_answers:
        b=tok(s['text']);match=sum((Counter(a)&Counter(b)).values())
        out[0]=max(out[0],float(a==b));out[1]=max(out[1],2.*match/(len(a)+len(b)) if match else 0.)
    return out
