"""Post-review decompositions and same-cost removal of the order requirement."""
import sys,collections,itertools,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from reader import *
from optimize import open_rows
def no_order(rows,edge,B):
    # Maximize the same exact utility as 'score_match', only enforcing the
    # already filtered outside threshold. Never expose relevance labels here.
    best=np.full(B+1,-1,np.int64);best[0]=0;link=[]
    for row in rows:
        opt=sorted(row.viable,key=lambda v:(v.score,v.l,v.r))
        val=np.full(B+1,-1,np.int64);idx=np.full(B+1,-1,int)
        for j,x in enumerate(opt):
            if x.cost>B:continue
            prev=best[:B+1-x.cost]
            want=val[x.cost:];u=prev+(x.score-edge[0])
            active=(prev>=0)&(u>want)
            want[active]=u[active];idx[x.cost:][active]=j
        link.append((idx,opt));best=val
    assert best[B]>=0
    tot=int(best[B]);path=[]
    for idx,A in reversed(link):
        y=idx[B];assert y>=0
        path.append(A[y]);B-=A[y].cost
    assert B==0
    return path[::-1],tot
def plan():
    setup()
    Q=np.load(O/'queries.npy',allow_pickle=False);V=np.load(O/'docs.npy',mmap_mode='r',allow_pickle=False)
    S=np.load(O/'scores.npy',allow_pickle=False)
    meta=take(O/'ready.json');plans=take(O/'choices.json');extra=take(O/'strong.json')
    off=np.cumsum([0]+[len(doc['ids'])+3 for doc in meta['docs']])
    proof={}
    for split in ('certificates','holdout-cert'):
        for e in take(R/(split+'.json')):proof[e['i']]=e
    byq={x['i']:x for name in ('oracle-input','holdout-oracle')for x in take(R/(name+'.json'))}
    ret=[]
    for i,rec in enumerate(plans):
        items,edge=open_rows(i,meta,Q,V,S,off)
        minimum=sum(min(x.cost for x in row.viable)for row in items)
        assert minimum<=rec['arms']['minimum']['total']
        z=dict(qid=i,set_min=minimum,arms={})
        if rec['feasible']:
            cap=rec['arms']['protect']['total']
            seq,s=no_order(items,edge,cap)
            assert sum(x.cost for x in seq)==cap
            opt=extra[i]['arms']['score_match']['positions']
            control=sum(next(x.score for x in items[j].viable if (x.l,x.r)==(l,r))-edge[0]for d,l,r,j,_ in opt)
            assert s>=control
            if s==control:
                seq=[next(x for x in items[j].viable if (x.l,x.r)==(l,r))for d,l,r,j,_ in opt]
            z['gain']=s-control
            scores=[(v.score,-u.doc)for u,v in zip(items,seq)]
            assert min(scores)>edge
            z['arms']['set_match']=dict(positions=[[r.doc,x.l,x.r,h,x.cost]for h,(r,x)in enumerate(zip(items,seq))],ordered=scores==sorted(scores,reverse=True))
        if i in proof:
            cert=proof[i];entry=byq[i]
            a=cert['methods']['path']['witness']
            inp=[[d,g[t][2],g[t][3],h,g[t][1]]for h,((d,g),t) in enumerate(zip(entry['rows'],a))]
            assert sum(x[-1]for x in inp)==cert['optimum']
            z['arms']['fresh']=dict(positions=inp,ordered=True)
        ret.append(z)
    value(O/'more.json',ret)
def score():
    cache=readcache()
    for line in (O/'additional.jsonl').read_text().splitlines():
        i,d,l,r,v,t,a,b=json.loads(line);cache[i,d,l,r]=(v,t,a,b)
    data=take(O/'ready.json');more=take(O/'more.json')
    seq=[k for k in keys(more,data)if k not in cache]
    print('additional reader inputs',len(seq),flush=True)
    f=O/'more-pred.jsonl';done=0
    if f.exists():
        for line in f.read_text().splitlines():
            i,d,l,r,v,t,a,b=json.loads(line)
            assert (i,d,l,r)==seq[done];cache[i,d,l,r]=(v,t,a,b);done+=1
    if done<len(seq):
        assert done%8==0
        rd=token("read");net=encoder('read')
        with f.open('a')as out:
            for j in range(done,len(seq),8):
                block=seq[j:j+8]
                probs=call(net,[prepare(*i,data,rd)for i in block])
                for key,ans in zip(block,probs):
                    print(json.dumps([*key,*ans]),file=out)
                    cache[key]=ans
                out.flush()
    plans=take(O/'choices.json');strong=take(O/'strong.json')
    result=[];summ=[]
    for i,main in enumerate(plans):
        q=data['tasks'][i];current=more[i]
        methods={**main['arms'],**strong[i]['arms'],**current['arms']}
        top_cost=methods['full']['positions'][0][-1]
        summ.append([i,main['cap'],top_cost,methods['minimum']['total'],current['set_min']])
        methods['first']=dict(positions=methods['full']['positions'][:1],ordered=False)
        for name,A in methods.items():
            v=[];source_ok=False;src=[];cost=0
            for d,l,r,h,c in A['positions']:
                cost+=c
                val,pred,*_=cache[i,d,l,r]
                acc=eval_metrics(q['answers'],pred)
                v.append((val,-h,d,*acc))
                if d==q['source']:
                    src=acc
                    doc=data['docs'][d]
                    source_ok=any(doc['units'][l][0]<=ans['answer_start']and ans['answer_start']+len(ans['text'])<=doc['units'][r][1]
                                  for ans in q['answers'])
            if 'covered'in A:assert source_ok==A['covered']
            _,_,leader,em,f1=max(v,default=(0,0,-1,0,0))
            src_em,src_f1=src or [0,0]
            lost=int(src_em and leader!=q['source']and not em)
            result.append([i,q['article'],name,int(main['feasible']),cost,int(A['ordered']),int(bool(src)),int(source_ok),src_em,src_f1,lost,em,f1])
    with (R/'decompose.csv').open('w')as f:
        w=csv.writer(f);w.writerow(['i','article','mode','feasible','cost','ordered','present','span','source_em','source_f1','wrong_alternative','em','f1']);w.writerows(result)
    with (R/'set-size.csv').open('w')as f:
        w=csv.writer(f);w.writerow(['i','cap','first','ordered_min','set_min']);w.writerows(summ)
    return result
def compare():
    data=np.genfromtxt(R/'decompose.csv',names=True,delimiter=',',dtype=None,encoding='utf8')
    sizes=np.genfromtxt(R/'set-size.csv',names=True,delimiter=',',dtype='int64')
    out=dict(set_feasible=int(sum(sizes['set_min']<=sizes['cap'])),rank_feasible=int(sum(sizes['ordered_min']<=sizes['cap'])),
             first_feasible=int(sum(sizes['first']<=sizes['cap'])),set_tokens=int(sizes['set_min'].sum()),rank_tokens=int(sizes['ordered_min'].sum()))
    t=take(O/'choices.json');aug=take(O/'strong.json')
    f=[i for i,a in enumerate(t)if a['feasible'] and a['arms']['full']['covered']and not a['arms']['minimum']['covered']]
    out.update(min_lost=len(f),recoverable=sum(aug[i]['oracle'] is not None and aug[i]['oracle']<=t[i]['cap']for i in f))
    print('sets',out)
    def summarize(a):
        return dict(n=len(a),cost=int(a['cost'].sum()),ordered=int(a['ordered'].sum()),span=int(a['span'].sum()),
            present=int(a['present'].sum()),source_em=int(a['source_em'].sum()),source_f1=float(a['source_f1'].mean()),
            comp_loss=int(a['wrong_alternative'].sum()),em=int(a['em'].sum()),F1=float(a['f1'].mean()),
            isolated_covered_em=int(a['source_em'][a['span']==1].sum()),comp_loss_covered=int(a['wrong_alternative'][a['span']==1].sum()))
    for label,mode in [('all',np.ones(len(data),bool)),('feasible',data['feasible']==1),('rescored',data['i']%12<2)]:
        out[label]={}
        for name in sorted(set(data['mode'])):
            part=data[mode & (data['mode']==name)]
            if not len(part):continue
            if label=='all' and len(part)!=576:continue
            if label=='rescored' and len(part)!=96:continue
            out[label][name]=summarize(part)
    for name in ('full','score_match','set_match','protect','first'):print(name,out['feasible'][name])
    def diff(x,y,mask):
        a=data[mask & (data['mode']==x)];b=data[mask & (data['mode']==y)]
        assert np.array_equal(a['i'],b['i'])
        if x=='set_match':assert np.array_equal(a['cost'],b['cost'])
        v=a['f1']-b['f1'];g=a['article'];tot=np.bincount(g,weights=v,minlength=48)
        n=np.bincount(g,minlength=48);ix=np.random.default_rng(8851).integers(0,48,(10000,48))
        return [float(v.mean()),*np.percentile(tot[ix].sum(axis=1)/n[ix].sum(axis=1),[2.5,97.5]).tolist()]
    out['diff']={a+'-'+b:diff(a,b,mask)for a,b,mask in [('set_match','score_match',data['feasible']==1),
        ('fresh','minimum',data['i']%12<2),('fresh','full',data['i']%12<2)]}
    value(R/'review-outcomes.json',out)
if __name__=='__main__':
    if '--analyze'not in sys.argv:plan();score()
    compare()
