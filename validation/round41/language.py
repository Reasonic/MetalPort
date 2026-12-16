"""Transfer the layout check to short prompts in unchanged encoder and decoder models."""
from contextlib import nullcontext
from pathlib import Path
import hashlib
import os
import sys
import json
import torch
from transformers import AutoModel,AutoModelForCausalLM
import metalport

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/round41'


def run(name):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    base=ROOT/'.cache/ports'/name
    digest=json.loads((ROOT/'evidence/round22/results.json').read_bytes())['attention']['flash-'+name+'-source']['sha256']
    for f,expected in digest.items():
        with (base/f).open('rb') as file:
            assert hashlib.file_digest(file,'sha256').hexdigest()==expected
    cls=AutoModelForCausalLM if name=='qwen' else AutoModel
    model=cls.from_pretrained(base,dtype=torch.float32,local_files_only=True,attn_implementation='sdpa').eval()
    opts={'use_cache':False} if name=='qwen' else {}
    tokens=torch.randint(100,20000,(2,9),generator=torch.Generator().manual_seed(108))
    ref={n:model(input_ids=tokens[:,:n],**opts)[0] for n in (4,8,9)}
    model.to('mps')
    report=dict(name=name,digests=digest,device='mps',fallback='0')
    for mode in ('native','source','dynamic'):
        rows=[]
        with (nullcontext() if mode=='native' else metalport.enable('mps',root=HERE,placement=mode,external_sdpa=True)) as active:
            for n,x in ref.items():
                out=model(input_ids=tokens[:,:n].to('mps'),**opts)[0]
                assert out.is_mps and out.isfinite().all()
                y=out.cpu()
                row=dict(length=n,relative_l2=((y-x).norm()/x.norm()).item(),max_abs=(y-x).abs().max().item())
                if name=='qwen':
                    row['same_top1']=int((x.argmax(-1)==y.argmax(-1)).sum())
                else:
                    row['min_cosine']=float(torch.cosine_similarity(x,y,dim=-1).min())
                print(name,mode,row,flush=True)
                rows.append(row)
            report[mode]=dict(rows=rows,calls=dict(active.counts) if active else {})
    (OUT/(name+'.json')).write_text(json.dumps(report,allow_nan=False))


if __name__=='__main__':
    with torch.inference_mode():
        run(sys.argv[1])
