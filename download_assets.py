"""Download pinned public model assets. No online dependency at inference time."""
import hashlib
import json
import urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent
FILES=[
 ('jackboyla/glirel-large-v0','40a523e12a8432d6da364cf2a195a28755ff04d3','pytorch_model.bin','models/glirel/pytorch_model.bin',1866504702),
 ('jackboyla/glirel-large-v0','40a523e12a8432d6da364cf2a195a28755ff04d3','glirel_config.json','models/glirel/glirel_config.json',1576),
 ('microsoft/deberta-v3-large','64a8c8eab3e352a784c658aef62be1662607476f','config.json','models/encoder/config.json',580),
 ('microsoft/deberta-v3-large','64a8c8eab3e352a784c658aef62be1662607476f','spm.model','models/encoder/spm.model',2464616),
 ('microsoft/deberta-v3-large','64a8c8eab3e352a784c658aef62be1662607476f','tokenizer_config.json','models/encoder/tokenizer_config.json',52),
]
def main():
    entries=[]
    for repo,rev,name,relative,size in FILES:
        p=ROOT/relative;p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists() or p.stat().st_size!=size:
            print('Downloading',repo,name,flush=True)
            temp=p.with_suffix(p.suffix+'.part')
            urllib.request.urlretrieve(f'https://huggingface.co/{repo}/resolve/{rev}/{name}',temp)
            if temp.stat().st_size!=size:raise RuntimeError(f'Incomplete download: {name}')
            temp.replace(p)
        sha=hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024),b''):sha.update(block)
        entries.append({'file':relative,'bytes':size,'sha256':sha.hexdigest(),'repository':repo,'revision':rev})
    (ROOT/'models/manifest.json').write_text(json.dumps(entries,indent=2))
    print('Model assets ready; offline inference enabled.')
if __name__=='__main__':main()
