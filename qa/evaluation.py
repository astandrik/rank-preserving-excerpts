"""Query-paired summaries of preassigned split runs, no inference."""
import sys,csv,json,collections,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import certificates as cc
def range_info(a):
    v=np.asarray(a,float)
    return dict(mean=float(v.mean()),p50=float(np.median(v)),p95=float(np.quantile(v,.95)),min=float(v.min()),max=float(v.max()))
def ratio(base,other,ix):
    a=np.asarray(base,float);b=np.asarray(other,float)
    return dict(ratio=float(a.sum()/b.sum()),ci=np.quantile(a[ix].sum(1)/b[ix].sum(1),[.025,.975]).tolist(),
                wins=int((a>b).sum()),loss=int((a<b).sum()))
def completion(q):
    ids,A=cc.separate(q['rows'])
    prices=[[t[1]for t in pool]for pool in A];full=[pool[0][0]for pool in A]
    return cc.online(ids,prices,full,tuple(q['edge']),lambda i,j:A[i][j][0])
def summarized(label):
    cases=take(R/('holdout-oracle.json'if label=='second'else'oracle-input.json'))
    rec=take(R/('holdout-cert.json'if label=='second'else'certificates.json'))
    verify=take(R/('independent-'+label+'.json'))
    fee=take(R/('priced-initial.json'if label=='first'else'priced-followup.json'))
    assert len(rec)==48==len(cases)==len(verify)==len(fee)
    dim={};maximum=[];steps=[];caps=[];trace=[]
    method={k:collections.Counter()for k in rec[0]['methods']}
    for z,r,xx,f in zip(cases,rec,verify,fee,strict=True):
        assert z['i']==r['i']==f['i']==xx[0] and r['cert']['opt']==xx[1]
        for k,c in r['methods'].items():
            for n in ('calls','rounds','tokens'):method[k][n]+=c[n]
        cn=completion(z)
        assert cn['value']==r['optimum'] and len(cn['calls'])==xx[2]
        target=r['full']*3//5;seen=0;stop=None;points=[]
        for low,high,n in cn['trace']:
            points.append([seen,low,high])
            if stop is None and (low>target or high<=target):
                assert (low>target)==(r['optimum']>target)
                stop=seen
            seen+=n
        points.append([seen,r['optimum'],r['optimum']])
        if stop is None: stop=seen
        caps.append(stop)
        trace.append(dict(i=z['i'],cap=target,total=seen,exp=r['exhaustive'],opened=points))
        maximum.append(max(t[0]for d,a in z['rows']for t in a)/2**48)
        steps.append(cn['rounds'])
    x=np.array([r['exhaustive']for r in rec])
    path=np.array([r['methods']['path']['calls'] for r in rec])
    small=np.array([r['cert']['opt'] for r in rec])
    sat=sum(r['optimum']*5<=3*r['full']for r in rec)
    dim=dict(n=48,all=int(x.sum()),sumfull=sum(r['full']for r in rec),minvol=sum(r['optimum'] for r in rec),
             methods=method,D_opt=int(small.sum()),D_price=sum(r['cert']['solo_witness']for r in rec),
             D_solo=sum(r['cert']['solo']for r in rec),D_interactions=sum(r['cert']['solo_witness']<r['cert']['opt']for r in rec),
             exactcount=int(sum(path==small)),max_score=max(maximum),lowout=min(r['edge'][0]for r in cases)/2**48,
             cap_probes=sum(caps),cap_passes=sat,max_round=max(steps),median_round=float(np.median(steps)),
             equal_calls=int(sum(path==x)),fraction_saved=range_info(1-path/x),
             ratio_instance=range_info(path/small),fees={k:sum(f[k]for f in fee)for k in ['all_fees','oracle','path_fee','balanced_fee','balanced_calls']})
    assert dim['max_score']+10/2**48<32 and dim['lowout']>-32
    value(R/('trace-'+label+'.json'),trace)
    return dim
def timed_oracle():
    a=take(R/'holdout-time.json')
    cert=take(R/'holdout-cert.json')
    labels=['path','serial','uniform','batch']
    t={k:[]for k in labels};data={}
    for label in labels:
        per=[]
        for j,row in enumerate(a):
            z=[v for v in row['times'] if v['method']==label]
            assert len(z)==2 and z[0]['calls']==z[1]['calls']
            assert cert[j]['i']==row['i']
            if label in ('path','uniform'):assert z[0]['calls']==cert[j]['methods'][label]['calls']
            t[label].append([v['time']for v in z]);per+=z
        z=np.array(t[label])
        data[label]=dict(time=range_info(z.mean(1)),total_by_pass=z.sum(0).tolist(),calls=sum(r['calls']for r in per)//2,
             symbols=sum(r['tokens']for r in per)//2,changed_values=sum(r['changed_scores']for r in per),max_delta=max(r['max_score_error']for r in per),
             invalid=sum(not r['order_ok']for r in per),wrong_cost=sum(not r['same_cost']for r in per))
    ix=np.random.default_rng(49013).integers(0,len(a),(10000,len(a)))
    for label in labels[1:]:
        y=np.array(t[label]);x=np.array(t['path'])
        data[label]['speed']=ratio(y.mean(1),x.mean(1),ix)
        data[label]['speed_passes']=(y.sum(0)/x.sum(0)).tolist()
    return data
def timed_reader():
    a=take(R/'reader-time.json')
    names=sorted(set(x['mode']for x in a))
    assert len(a)==48*3*len(names)
    result={}
    for mode in ['all','feasible']:
        data={};t={}
        for k in names:
            z=[t0 for t0 in a if t0['mode']==k and(mode=='all'or t0['feasible'])]
            ids=sorted({r['i']for r in z})
            assert len(ids)==(48 if mode=='all'else 22)
            t[k]=np.array([[next(row['time']for row in z if row['rep']==j and row['i']==q)for j in range(3)]for q in ids])
            data[k]=dict(n=len(ids),time=range_info(np.median(t[k],1)),padded=sum(r['padded']for r in z)//3,
                 drift=sum(r['different']for r in z),pair_drift=sum(r['pair_different']for r in z),pairs=sum(r['count']for r in z))
        ix=np.random.default_rng(5837).integers(0,len(ids),(10000,len(ids)))
        for k in names:
            data[k]['speed']=ratio(np.median(t['full'],1),np.median(t[k],1),ix)
        result[mode]=data
    return result
if __name__=='__main__':
    what=sys.argv[1]if len(sys.argv)>1 else 'all'
    if what in ('first','all','second'):
        A=summarized('first');value(R/'audit-first.json',A);print('first',A)
    if what in ('second','all'):
        B=summarized('second');value(R/'audit-second.json',B);print('second',B)
        b=timed_oracle();value(R/'oracle-speed.json',b);print('speed',b)
    if what in ('reader','all'):
        C=timed_reader();value(R/'reader-speed.json',C);print('reader',C)
