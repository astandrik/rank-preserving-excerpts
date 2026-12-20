"""Exploratory direct comparison of the last unknown selector to the optimistic path."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from holdout import *
def main():
    setup()
    root=O/'last';root.mkdir(exist_ok=True)
    rt=encoder('retrieve');tok=token('retrieve')
    data=take(O/'ready.json');qplans=take(O/'choices.json')[1::12];skip=set(data['skip'])
    Q=np.load(O/'queries.npy',allow_pickle=False).astype(np.float64);Z=np.load(O/'scores.npy',allow_pickle=False)
    for _ in range(2):infer(rt,[[5100,2350,1106,2585]*k for k in (10,20,30,40,50,60)],'d')
    rand=random.Random(15930)
    allrows=[];start=time.monotonic()
    for q in qplans:
        i=q['qid'];dest=root/(str(i)+'.json')
        order=['path','last'];rand.shuffle(order)
        if not dest.exists():
            ids,price,options=catalog(data,q)
            edge=(q['edge'][0]//128,q['edge'][1])
            full=[int(Z[i,d])for d in ids]
            recs=[]
            for rep in range(2):
                for label in (order if rep==0 else order[::-1]):
                    x,scores=measure(label,rt,tok,Q[i],data,skip,ids,full,price,options,edge)
                    x.update(method=label,pass_id=rep,observed=[[k,j,z]for(k,j),z in scores.items()])
                    recs.append(x)
            file=dest.with_suffix('.new');value(file,dict(i=i,trials=recs));file.rename(dest)
        allrows.append(take(dest))
        if len(allrows)%4==0:print(len(allrows),round(time.monotonic()-start,2),flush=True)
    # The independent scoring trials above have no access to the previous score table.
    reference=take(R/'holdout-oracle.json');opt=take(R/'holdout-cert.json')
    for t,X,Y in zip(allrows,reference,opt,strict=True):
        assert t['i']==X['i']==Y['i']
        for a in t['trials']:
            assert a['value']==Y['optimum'] and a['calls']==Y['methods'][a['method']]['calls']
            assert all(X['rows'][j][1][e][0]==z for j,e,z in a.pop('observed'))
    value(R/'last-raw.json',allrows)
    print('checked',len(allrows))
def analyze():
    from evaluation import ratio,range_info
    T0=take(R/'last-raw.json')
    ix=np.random.default_rng(15930).integers(0,len(T0),(10000,len(T0)))
    x={};t={}
    for name in ['path','last']:
        t[name]=np.array([[u['time']for u in rec['trials']if u['method']==name]for rec in T0])
        x[name]=dict(mean_time=range_info(t[name].mean(1)),pass_sums=t[name].sum(0).tolist(),
            calls=sum(u['calls']for v in T0 for u in v['trials']if u['pass_id']==0 and u['method']==name))
    x['ratio_last_over_path']=ratio(t['last'].mean(1),t['path'].mean(1),ix)
    value(R/'last-speed.json',x);print(x)
if __name__=='__main__':
    if '--analyze'not in sys.argv:main()
    analyze()
