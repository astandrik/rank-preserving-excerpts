"""Aggregate only. Keep the query as the sampling unit, never papers or translations."""
from pathlib import Path
import csv, json, collections
import numpy as np
D=Path(__file__).resolve().parents[1];R=D/'results'
def read(model):
    n=215 if model=='visual'else 300
    out=[{},{}]
    for file in ('policy','fair'):
        with open(R/f'{model}-{file}.csv') as f:
            for z in csv.DictReader(f):
                data=out[int(z['sent'])]
                k=z['policy']
                if k not in data:data[k]=np.full((n,10,5),-1,dtype=np.int64)
                q=int(z['q']);p=int(z['rank'])
                assert data[k][q,p,0]<0
                data[k][q,p]=[int(z[s])for s in ('doc','n','size','grade','hit')]
    for group in out:
        if not group:continue
        a=group['order']
        assert all((t>=0).all() and (t[:,:,2]<=t[:,:,1]).all() and (t[:,:,[0,1,3]]==a[:,:,[0,1,3]]).all() for t in group.values())
        assert (group['ties'][:,:,2].sum(axis=1)==a[:,:,2].sum(axis=1)).all()
        sizes=np.stack([a[:,:,2]]+[group[f'full{i}'][:,:,2]for i in range(1,11)],axis=1)
        costs=sizes.sum(2)
        assert (np.diff(costs,axis=1)>=0).all()
        budget=group['head_anchor'][:,:,2].sum(axis=1)
        index=(costs<=budget[:,None]).sum(1)-1
        assert (index>=1).all()
        candidates=np.stack([a]+[group[f'full{i}']for i in range(1,11)],axis=1)
        adaptive=candidates[np.arange(n),index]
        assert (adaptive[:,:,2].sum(1)<=budget).all()
        group['rank_prefix_at_budget']=adaptive
        drop=a.copy();enough=a[:,:,1].cumsum(axis=1)<=budget[:,None]
        drop[:,:,2]=a[:,:,1]*enough;drop[:,:,4]=(a[:,:,3]>0)*enough
        group['truncated_list_at_budget']=drop
    return out
def stats(group,grade,ix):
    a=group['order'];mask=a[:,:,3]==grade;ranks=mask.sum(0).tolist()
    n=int(mask.sum())
    assert n>0
    eligible=mask.sum(1)
    total=a[:,:,1].sum(1)
    ans={'queries':len(a),'observed':n,'distinct':int((eligible>0).sum()),'rank_frequency':ranks,'full_size':int(total.sum()),'arms':{}}
    kept={};cost={}
    for name,g in group.items():
        k=((g[:,:,4]>0)&mask).sum(1);kept[name]=k
        c=g[:,:,2].sum(1);cost[name]=c
        ans['arms'][name]=dict(positions=int(c.sum()),fraction=float(c.sum()/total.sum()),hits=int(k.sum()),rate=float(k.sum()/n),
            queries_any=int((k>0).sum()),queries_all=int(((eligible>0)&(k==eligible)).sum()),
            avg_count=float(np.mean((g[:,:,2]>0).sum(axis=1))),mean_per_pair=float(np.mean(g[:,:,2][mask]/g[:,:,1][mask])))
    if grade==1 and 'long3'not in group:return ans
    metrics={}
    for x,y in [('head_anchor','order'),('head_anchor','full1'),('head_anchor','full2'),('head_anchor','head_first'),('head_anchor','head_long'),
        ('head_anchor','rank_prefix_at_budget'),('head_anchor','truncated_list_at_budget'),('full3','order'),('order','exact')]:
        if y not in kept:continue
        d=kept[x]-kept[y]
        kdiff=d[ix].sum(1)/eligible[ix].sum(1)
        cdiff=(cost[x]-cost[y])[ix].sum(1)/total[ix].sum(1)
        metrics[x+'-'+y]=dict(hits=int(d.sum()),positive_queries=int((d>0).sum()),negative_queries=int((d<0).sum()),
            paired_percentile95_hit_diff=np.quantile(kdiff,[.025,.975]).tolist(),
            paired_percentile95_cost_diff=np.quantile(cdiff,[.025,.975]).tolist())
    ans["comparisons"]=metrics
    return ans
def main():
    result={};matching={}
    for model in ['primary','v2','bge','visual']:
        a,b=read(model);n=len(a['order'])
        ix=np.random.default_rng(56781).integers(0,n,(5000,n))
        if model=='visual':
            result['visual']=stats(a,2,ix);result['visual1']=stats(a,1,ix)
            assert result['visual']['arms']['order']['hits']==result['visual']['arms']['ties2']['hits']==2
        else:
            m=stats(a,1,ix)
            s=stats(b,1,ix)
            proof=np.genfromtxt(R/(model+'-proof-coverage.csv'),delimiter=',',names=True)
            curves=np.genfromtxt(R/(model+'-curves.csv'),delimiter=',',names=True,dtype=np.int64)
            base=np.genfromtxt(R/(('text' if model=='primary' else model)+'-crops.csv'),delimiter=',',names=True,dtype=np.int64)
            for t,z in enumerate([m,s]):
                X=proof[(proof['available']==1)&(proof['sent']==t)]
                stats0=curves[curves['sent']==t];v=base[base['sent']==t]
                assert z['arms']['order']['hits']==int(stats0['hits'].sum())==int(X['order_hit'].sum())
                assert z['arms']['ties']['hits']==int(stats0['tie_hits'].sum())
                assert z['arms']['order']['positions']==int(stats0['order'].sum())
                assert z['arms']['exact']['positions']==int(v['same_size'].sum())
                for k in (1,2,3,5,10):assert z['arms'][f'full{k}']['positions']==int(stats0[f'whole_{k}'].sum())
                z['diagnostic']=dict(gold_order=int(stats0['oracle'].sum()),queries_extra=int((stats0['oracle']>stats0['order']).sum()),
                    blind=int((X['order_fraction']==0).sum()), avg_gold_cover=float(X['order_fraction'].mean()),
                    same_length_can_fit=int(X['order_fits'].sum()),random_contiguous_hits=float(X['order_random'].sum()),
                    gold_extra=int((stats0['oracle']-stats0['order']).sum()),
                    gold_extra_on_annotated_queries_fraction=float((stats0['oracle']-stats0['order']).sum()/stats0['order'][stats0['gold']>0].sum()),
                    set_hits=int(X['set_hit'].sum()),score_hits=int(X['same_hit'].sum()),set_positions=int(v['set_size'].sum()),same_positions=int(v['same_size'].sum()))
            result[model]=m;result[model+'_sent']=s
            matching[model]={(int(q),int(x[0])):{k:int(M[q,j,4])for k,M in a.items()} for q,o in enumerate(a['order'])for j,x in enumerate(o)if x[3]==1}
        t=result[model]
        print(model,t['observed'],t['distinct'],[(p,t['arms'][p]['hits'],round(t['arms'][p]['fraction'],4))for p in
          ['order','exact','expand','full1','full2','head_anchor','head_first','rank_prefix_at_budget','truncated_list_at_budget']])
    common=set.intersection(*(set(t)for t in matching.values()))
    result['common']={'pairs':len(common),'queries':len(set(i for i,d in common))}
    for name,s in matching.items():result['common'][name]={k:sum(s[x][k]for x in common) for k in next(iter(s.values()))}
    (R/'comparison.json').write_text(json.dumps(result,indent=1)+'\n')
if __name__=='__main__':main()
