from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fetch_info import download,TARGET
URL='https://huggingface.co/datasets/robro612/scifact_answerai_colbert_small/resolve/56439c5e5429f6ac5357786db850a257ef4a771f/'
files="""doc_ids.npy 186716 7ec7f980b9222aefb28f8a40168b68034e4d5eb51a4b7b5d350f0e3cb68a6aa4
doclens.npy 20860 fe01f3517524a13429e6ebfb1b5d11b81495e6b5d9bd5f24da11fe14d261da86
gt_top100.tsv 639885 1969be28f2bfd3b0ba9e033564ef5a979595dd6e3d0f90641b1763b1aa35d5ee
qrels.test.tsv 5702 78d5a750c2fff67dbcd38aaceaf2d556b706eb2c6cb82fa3872b27956de11b35
queries.npy 3686528 4a70900bf6161faaa18df01e06d6bafcd6801ed829f32bd2a61c690c41c0e180
queries_ids.npy 4928 5fe31500eee1e214e318d00506f2e95867a513ac25ee328c5ba726cb968f4f8f
query_lens.npy 1328 c7f830627ccd39f7987d8c435950860708a9190a04be25d4a488b0a6e698adeb
documents.npy 234506624 0c82ef835daefda0cb84cd73e5f7636f28e6c843c95df4ce807a1bd239ea7844"""
if __name__=='__main__':
    d=TARGET/'sci'
    d.mkdir(exist_ok=True,parents=True)
    for line in files.splitlines():
        n,l,h=line.split()
        download(URL+n,d/n,int(l),h)
