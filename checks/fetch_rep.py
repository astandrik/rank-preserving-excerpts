"""Verify checksums from a pinned HF dataset card. No external code."""
from pathlib import Path
import json,hashlib,subprocess,sys,os,re
C=Path(__file__).resolve().parent;D=C.parent/'tmp'
def digest(p,length,h):
    if p.stat().st_size!=length:return False
    if len(h)==64:
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()==h
    assert len(h)==40 and length<5_000_000
    return hashlib.sha1(('blob %d\0'%length).encode()+p.read_bytes()).hexdigest()==h
def get(tag,cfg):
    path=D/tag
    path.mkdir(exist_ok=True)
    for n,(l,h) in sorted(cfg['files'].items(),key=lambda t:t[1][0]):
        assert n in ('doc_ids.npy','doclens.npy','documents.npy','queries.npy','queries_ids.npy','query_lens.npy','qrels.test.tsv','gt_top100.tsv','token_ids.npy')
        dst=path/n
        if not dst.exists():
            other=D/'sci'/n
            if other.exists()and digest(other,l,h):dst.write_bytes(other.read_bytes())
            else:
                assert re.fullmatch(r'robro612/scifact_[a-z0-9_]+',cfg['repo'])and re.fullmatch('[0-9a-f]{40}',cfg['rev'])and 0<l<340_000_000
                url='https://huggingface.co/datasets/'+cfg['repo']+'/resolve/'+cfg['rev']+'/'+n
                temp=path/(n+'.received')
                subprocess.run(['curl','-q','-fsSL','--proto','=https','--max-time','180','--max-filesize',str(l),'--retry','2','-o',str(temp),url],check=True)
                assert digest(temp,l,h),n
                temp.rename(dst)
        assert digest(dst,l,h)
        print(tag,n,l,flush=True)
if __name__=='__main__':
    for tag,cfg in json.loads((C/'replicas.json').read_text()).items():
        assert tag in ('v2','bge')
        get(tag,cfg)
