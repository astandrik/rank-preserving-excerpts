"""Get three pinned public numeric tables. No source evaluation. Never unpickle."""
import hashlib, pathlib, os, urllib.request
BASE='https://huggingface.co/datasets/WenxingZhu/infovqa_colqwen2_embeddings/resolve/753deb3c1ce3e314d4ed3f0c78256f61fda4a3cc/data/'
TARGET=pathlib.Path(__file__).resolve().parents[1]/'tmp'
FILES={
    'queries': (2560359,'5e368d30e9f917765ed707865725f13ccb39d09a62598c01077cb24978df8c98'),
    'qrels': (6868,'0ca92bd81953935a0ea88f647f68b7a3e969ebc0c6b16397117e4ee0f98aa568'),
    'corpus': (246950727,'2486dd6f3e121efe4b8fc90c763850777aaf31d1a809de73e7aec6fa0c672986')}
def download(url,p,size,sha):
    def valid(f):
        if f.stat().st_size!=size:raise ValueError((f.name,f.stat().st_size,size))
        with f.open('rb') as g:
            if hashlib.file_digest(g,'sha256').hexdigest()!=sha:raise ValueError(f.name)
    if not p.exists():
        tmp=p.with_suffix('.partial')
        try:
            with urllib.request.urlopen(url,timeout=70) as r, tmp.open('xb') as f:
                if not r.url.startswith('https://'):raise ValueError('protocol')
                while block:=r.read(1<<20):
                    if f.tell()+len(block)>size:raise ValueError('size')
                    f.write(block)
            valid(tmp)
            tmp.rename(p)
        except urllib.error.HTTPError as ex:raise SystemExit((p.name,ex.code))
    valid(p)
    print(p.name, size, sha,flush=True)
if __name__=='__main__':
    TARGET.mkdir(exist_ok=True)
    for tag,(size,sha) in FILES.items():download(BASE+tag+'/test.parquet',TARGET/(tag+'.parquet'),size,sha)
