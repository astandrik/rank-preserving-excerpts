"""Offline numerical audit by default. Other modes explicitly fetch public inputs."""
import os,sys,subprocess,json,hashlib,shutil
from pathlib import Path
D=Path(__file__).resolve().parent
os.chdir(D);T=D/'tmp';R=D/'results'
for key in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS'):os.environ[key]='1'
def digest(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def manifest():
    entries=(D/'SHA256SUMS').read_text().splitlines();bad=[]
    for x in entries:
        h,path=x.split('  ',1)
        f=(D/path).resolve()
        if D not in f.parents or not f.is_file() or h!=digest(f):bad.append(path)
    if bad:raise ValueError('unexpected changes in '+str(bad))
    print('verified',len(entries),'checksums')
def run(*a,out=None):
    print('+',' '.join(str(x).replace(str(D),'.')for x in a),flush=True)
    if out is not None:
        with out.open('w')as f:subprocess.run(a,stdout=f,check=True)
    else:subprocess.run(a,check=True)
def py(f,*a):run(sys.executable,'-IBu',f,*a)
def qa(f,*a):py('qa/'+f+'.py',*a)
def chk(f,*a):py('checks/'+f+'.py',*a)
def cxx(name,output=None,lib=False,options=()):
    run(os.environ.get('CXX','c++'),'-O3','-std=c++20','-Wall','-Wextra',*options,
        *(['-fPIC','-dynamiclib'if sys.platform=='darwin'else'-shared']if lib else[]),
        'checks/'+name+'.cpp','-o',str(T/((output or name)+('.dylib'if lib else''))))
def numerical():
    manifest()
    qa('certify');qa('verify_results')
    # Run independent synthetic tests in a scratch copy, never rewriting supplied records.
    import tempfile
    with tempfile.TemporaryDirectory(prefix='excerpt-tests-') as t:
        temp=Path(t)
        shutil.copytree('qa',temp/'qa')
        (temp/'results'/'qa').mkdir(parents=True)
        for s in ('oracle-input','holdout-oracle','certificates','holdout-cert'):
            shutil.copyfile(R/'qa'/(s+'.json'),temp/'results/qa'/(s+'.json'))
        for f in ('cert_test','ratios','numeric'):py(str(temp/'qa'/(f+'.py')))
        for name in ('certificate-tests','ratio-tests','numeric'):
            r=Path('results')/'qa'/(name+'.json')
            assert json.loads(r.read_text())==json.loads((temp/r).read_text())
    print('OFFLINE VERIFICATION PASSED')
def full_qa():
    if (T/'qa').exists():raise RuntimeError('Start in a fresh extraction. This prevents reuse of prior oracle or timing results.')
    qa('fetch');qa('retrieve');qa('optimize');qa('controls')
    qa('reader');qa('additional');qa('statistics_qa');qa('reencode')
    qa('score_oracle');qa('certificates');qa('holdout')
    qa('bench_reader');qa('last_selector');qa('reviewer_checks')
    for s in ('cert_test','ratios','numeric','audit_independent','priced','scope','equalities','evaluation','verify_results'):qa(s)
def full_frozen():
    if any((T/k).exists()for k in ['textwin.npy','top.bin','unmasked.npy','v3/scores.npy']):
        raise RuntimeError('use a fresh extraction')
    T.mkdir(exist_ok=True)
    for name in ['fetch_info','fetch_sci','fetch_rep','fetch_v3']:chk(name)
    for name in ['tokens','intervals']:cxx(name,lib=True)
    cxx('crops')
    cxx('policies',options=('-Wno-unused-function',))
    cxx('policies','fair',options=('-DFAIR_CONTROLS','-Wno-unused-function'))
    for name in ['grid','score','text_rank','scialign','crop_input']:chk(name)
    run(T/'crops',T/'top.bin',T/'top-crop.dat','image',out=R/'page-crops.csv')
    run(T/'crops',T/'text.bin',T/'text-crop.dat','text',out=R/'text-crops.csv')
    for name in ['replicate','reference_depth','review_spans','visual']:chk(name)
    v=[T/'v3/visual.bin',T/'v3/visual.dat','image']
    run(T/'crops',*v,out=R/'visual-crops.csv')
    chk('visual_metrics');chk('example')
    for kind,exe in [('policy','policies'),('fair','fair')]:
        for label,tag in [('primary',''),('v2','v2-'),('bge','bge-')]:
            run(T/exe,T/(tag+'text.bin'),T/(tag+'text-crop.dat'),'text',out=R/(label+'-'+kind+'.csv'))
        run(T/exe,*v,T/'v3/grades.dat',out=R/('visual-'+kind+'.csv'))
    chk('analyze');chk('ablate')
def build():
    T.mkdir(exist_ok=True)
    py('paper/figures.py')
    env=dict(os.environ,TECTONIC_CACHE_DIR=str(T/'tex-cache'))
    subprocess.run(['tectonic','--untrusted','--keep-logs','article.tex'],cwd=D/'paper/src',env=env,check=True)
if __name__=='__main__':
    if sys.flags.optimize:raise SystemExit('Use assertions, without -O.')
    if len(sys.argv)>2:raise SystemExit('one mode at a time')
    mode=sys.argv[1]if len(sys.argv)>1 else 'verify'
    if mode=='verify':numerical()
    elif mode=='qa':full_qa()
    elif mode=='frozen':full_frozen()
    elif mode=='paper':build()
    elif mode=='hash':manifest()
    else:raise SystemExit('verify | qa | frozen | paper | hash')
