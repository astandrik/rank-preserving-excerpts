from pathlib import Path
import json, subprocess,hashlib
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
TMP=ROOT/'tmp'
def valid(f,n,h):
    if not f.is_file() or f.stat().st_size!=n:return False
    if len(h)==64:
        with f.open('rb')as g:return hashlib.file_digest(g,'sha256').hexdigest()==h
    assert len(h)==40 and n<1_000_000
    return hashlib.sha1(('blob %d\0'%n).encode()+f.read_bytes()).hexdigest()==h
def take(path,url,length,digest):
    if not path.exists():
        dst=path.with_suffix(path.suffix+'.transit')
        subprocess.run(['curl','-q','--proto','=https','--max-filesize',str(length),'--max-time','200','--retry','2','-fLsS','-o',str(dst),url],check=True)
        if not valid(dst,length,digest):raise ValueError(path.name)
        dst.rename(path)
    if not valid(path,length,digest):raise ValueError(path.name)
    print(path.name,length,flush=True)
def main():
    TMP.mkdir(exist_ok=True)
    take(TMP/'squad.json','https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json',4854279,'95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9')
    for tag,z in json.loads((HERE/'models.json').read_text()).items():
        assert tag in ['retrieve','read'] and z['repo'] in ['lightonai/answerai-colbert-small-v1-onnx','Xenova/distilbert-base-cased-distilled-squad']
        out=TMP/tag;out.mkdir(exist_ok=True)
        for name,(n,h)in sorted(z['files'].items(),key=lambda t:t[1][0]):
            assert name in ['model.onnx','onnx/model.onnx','tokenizer.json','config.json','onnx_config.json']
            assert 0<n<=265_000_000
            take(out/Path(name).name,'https://huggingface.co/'+z['repo']+'/resolve/'+z['rev']+'/'+name,n,h)
if __name__=='__main__':main()
