from pathlib import Path
import json,sys,subprocess
C=Path(__file__).resolve().parent;sys.path.insert(0,str(C))
from fetch_rep import digest
root=C.parent/'tmp/v3'
def main():
    root.mkdir(exist_ok=True)
    a=json.loads((C/'vidore.json').read_text())
    assert a['repo']=='WenxingZhu/vidore_v3_computer_science_embedding' and a['rev']=='0e47796f5323636409a8bfc0fa5e675db6dc57e0'
    for name,(n,h) in sorted(a['files'].items(),key=lambda t:t[1][0]):
        part,base=name.split('/')
        assert part in ['queries','corpus','qrels','documents_metadata'] and base.endswith('.parquet') and base[0].isalpha() and 0<n<400_000_000
        dst=root/(part+'-'+base)
        if not dst.exists():
            tmp=dst.with_suffix('.part')
            subprocess.run(['curl','-q','-fsSL','--proto','=https','--retry','2','--max-time','210','--max-filesize',str(n),'-o',str(tmp),'https://huggingface.co/datasets/'+a['repo']+'/resolve/'+a['rev']+'/'+name],check=True)
            assert digest(tmp,n,h)
            tmp.rename(dst)
        assert digest(dst,n,h)
        print(name,n,flush=True)
if __name__=='__main__':main()
