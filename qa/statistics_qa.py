"""Aggregate paired outcomes. Unit is a SQuAD question nested within an article."""
import sys,csv,math,json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parents[1];O=D/'tmp/qa';R=D/'results/qa'
def rows(name):
    with (R/name).open()as f:return list(csv.DictReader(f))
def pct(x):return np.percentile(x,[2.5,97.5]).tolist()
def main():
    data=rows('reader.csv')+rows('additional.csv')
    tasks=json.loads((O/'choices.json').read_text())
    aug=json.loads((O/'strong.json').read_text())
    feasible=np.array([x['feasible'] for x in tasks])
    eligible=np.array([x["oracle"]is not None for x in aug])
    labels=np.array([x['article']for x in tasks]);assert (labels==np.arange(576)//12).all()
    assert len(data)==7*len(tasks)+2*feasible.sum()
    scores={}
    keys=['context','input','count','ordered','span','em','f1','em_first','f1_first']
    for row in data:
        tag=row['mode'];i=int(row['i'])
        q=scores.setdefault(tag,{k:np.full(576,np.nan)for k in keys})
        assert np.isnan(q['context'][i])and int(row["article"])==labels[i]
        for k in keys:q[k][i]=float(row[k])
        if tag in ['prefix','protect','matched','score_match','score_cap','local','drop'] and feasible[i]:
            assert q['context'][i]<=int(row['cap'])
    for k in ['matched','score_match']:
        assert np.array_equal(scores['protect']['input'][feasible],scores[k]['input'][feasible])
    res={}
    rng=np.random.default_rng(8851)
    idx=rng.integers(0,48,(10000,48))
    for desc,sel in [('feasible',feasible),('all',np.ones_like(feasible)),('infeasible',~feasible)]:
        count=np.bincount(labels[sel],minlength=48)
        denomin=count[idx].sum(axis=1)
        assert denomin.min()>0
        groups={}
        for name,raw in scores.items():
            if name.startswith('score_')and desc!='feasible':continue
            keep={k:float(v[sel].mean())for k,v in raw.items()}
            assert all(np.isfinite(x)for x in keep.values())
            keep['input_ratio']=keep['input']/scores['full']['input'][sel].mean()
            keep['context_ratio']=keep['context']/scores['full']['context'][sel].mean()
            keep['exact_count']=int(raw['em'][sel].sum())
            keep['span_count']=int(raw['span'][sel].sum())
            keep['ordered_count']=int(raw['ordered'][sel].sum())
            keep['over_cap']=sum(int(raw['context'][i]>row['cap'])for i,row in enumerate(tasks)if sel[i])
            groups[name]=keep
        diffs={}
        for a,b in [('protect','matched'),('protect','score_match'),('protect','score_cap'),('protect','full'),('protect','minimum'),('protect','prefix'),('protect','drop'),('protect','local'),('minimum','full'),('local','full'),('drop','full'),('score_cap','full')]:
            if a not in groups or b not in groups:continue
            pair={}
            for k in ['em','f1','span','f1_first']:
                delta=scores[a][k][sel]-scores[b][k][sel]
                total=np.bincount(labels[sel],weights=delta,minlength=48)
                ci=pct(total[idx].sum(axis=1)/denomin)
                pair[k]=dict(mean=float(delta.mean()),ci95=ci,wins=int((delta>0).sum()),losses=int((delta<0).sum()))
            diffs[a+'-'+b]=pair
        res[desc]=dict(n=int(sel.sum()),n_titles=int((count>0).sum()),arms=groups,contrasts=diffs)
    oracle=[x['oracle'] for x in aug]; under=[i for i,x in enumerate(oracle)if x is not None and x<=tasks[i]['cap']]
    res['gold']=dict(accessible=int(eligible.sum()),accessible_inside_feasible=int((eligible&feasible).sum()),feasible_with_answer=len(under))
    res['layouts_changed']=sum(tasks[i]['arms']['protect']['positions']!=tasks[i]['arms']['matched']['positions']for i in range(576)if feasible[i])
    res['thresholds']={}
    for rho in [40,50,60,70,80]:
        s=np.array([q['arms']['minimum']['total']*100<=rho*q['arms']['full']['total']for q in tasks])
        means=s.reshape(48,12).mean(axis=1)
        res['thresholds'][rho]=dict(feasible=int(s.sum()),ratio=float(s.mean()),ci95=pct(means[idx].mean(1)))
    res['reencoded']={}
    x=rows('context.csv')
    for mode in ['full','minimum','protect','matched']:
        p=[q for q in x if q['mode']==mode and(mode in ('full','minimum')or int(q['feasible']))]
        res['reencoded'][mode]=dict(n=len(p),same1=sum(int(t['same1'])for t in p),top10_members=sum(int(t['kept'])for t in p),same_order=sum(int(t['ordered'])for t in p))
    (R/'effect.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
    print(res['gold'],res['layouts_changed'])
    for k,g in res['feasible']['arms'].items():print(k,[round(g[x],4)for x in ('context_ratio','span','f1','em','ordered')])
    print('PRIMARY',res['feasible']['contrasts']['protect-matched']['f1'])
if __name__=='__main__':main()
