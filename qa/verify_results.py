"""Offline audit without model downloads. Run from a copy of the supplied artifact."""
from pathlib import Path
import csv,json,statistics,math,hashlib,sys
C=Path(__file__).resolve().parent
sys.path.insert(0,str(C))
import certificates as cert
import audit_independent as auditor
import verify_api
D=C.parent;R=D/'results/qa'
def csvfile(p):
    with p.open()as f:return list(csv.DictReader(f))
def data(n):return json.loads((R/(n+'.json')).read_text())
def check_tables():
    for group,ref,equality,expect in [('oracle-input','certificates','first',(8095,5099,5260,4566)),
                                        ('holdout-oracle','holdout-cert','second',(9406,5607,5766,4611))]:
        rows=data(group);claims=data(ref);verified=data('independent-'+equality)
        assert len(rows)==48
        summed=[0]*4
        for x,z,v in zip(rows,claims,verified,strict=True):
            assert json.loads(json.dumps(cert.inspect(x)))==z
            assert auditor.audit(x,z)==v
            ids,V=cert.separate(x['rows'])
            result=cert.online(ids,[[c for _,c,_ in g]for g in V],[g[0][0]for g in V],tuple(x['edge']),lambda i,j:V[i][j][0])
            n=0
            for a,b,u in result['trace']:
                if a*5>z['full']*3 or b*5<=z['full']*3:break
                n+=u
            summed=[a+b for a,b in zip(summed,[z['exhaustive'],v[1],v[2],n])]
        assert tuple(summed)==expect
        print(equality,dict(zip(['all','minimum certificate','online','cap-only'],summed)),flush=True)
def check_reader():
    Y=csvfile(R/'reader.csv')+csvfile(R/'additional.csv')
    rows={(int(y['i']),y['mode']):y for y in Y};assert len(rows)==len(Y)
    ids=[i for i in range(576)if int(rows[i,'minimum']['context'])<=int(rows[i,'minimum']['cap'])]
    assert len(ids)==307
    for i in ids:
        assert len({(rows[i,k]['context'],rows[i,k]['input'])for k in ('protect','matched','score_match')})==1
    f=data('effect')
    for k,v in f['feasible']['arms'].items():
        w=[rows[i,k]for i in ids]
        assert len(w)==307
        for field in ['em','f1','count','context','span','f1_first','ordered']:
            assert math.isclose(v[field],statistics.mean(float(r[field])for r in w),rel_tol=1e-12)
    rr=csvfile(R/'set-size.csv');assert len(rr)==576
    assert sum(int(r['set_min'])<=int(r['cap'])for r in rr)==516
    assert all(int(r['first'])<=int(r['cap']) for r in rr)
    other=csvfile(R/'decompose.csv')
    for m in ('fresh','full','minimum'):
        v=[r for r in other if r['mode']==m and int(r['i'])%12<2]
        assert len(v)==96
        assert abs(statistics.mean(float(y['f1'])for y in v)-data('review-outcomes')['rescored'][m]['F1'])<1e-10
    v=[r for r in other if r['mode']=='set_match'];assert len(v)==len(ids)
    assert all(int(y['cost'])==int(rows[int(y['i']),'score_match']['context'])for y in v)
    print('All 576 reader cases and the same-cost comparison agree.')
def check_evidence():
    for name,n,h,unc in [('text',140,4,57),('v2',66,3,28),('bge',138,0,32),('visual',154,2,None)]:
        p='primary'if name=='text'else name
        for method,goal in [('order',h),('ties' if p!='visual' else 'ties2',h)]:
            r=[u for u in csvfile(D/'results'/(p+'-policy.csv')) if u['policy']==method and u['sent']=='0']
            s=[u for u in r if u['grade']==('2' if p=='visual' else '1')]
            assert len(s)==n and sum(int(y['hit'])for y in s)==goal
        if unc is not None:
            r=[u for u in csvfile(D/'results'/(name+'-crops.csv')) if u['sent']=='1'and u['gold']=='1']
            assert len(r)==n and sum(int(y['order_hit'])for y in r)==unc
    print('Evidence counts verified from individual selected options.')
def check_timing():
    v=data('holdout-time')
    assert len(v)==48
    for m in ['path','serial','uniform','batch']:
        t=[a for x in v for a in x['times']if a['method']==m]
        assert len(t)==96 and all(r['order_ok']and r['same_cost']for r in t)
        if m!='batch':assert not any(r['changed_scores']for r in t)
        mean=statistics.mean(x['time']for x in t)
        assert math.isclose(mean,data('oracle-speed')[m]['time']['mean'],rel_tol=1e-12)
    print('Paired timings agree with the timing records.')
if __name__=='__main__':
    if sys.flags.optimize:raise SystemExit('run with assertions enabled')
    check_tables();verify_api.run();check_reader();check_evidence();check_timing()
    print('PASS')
