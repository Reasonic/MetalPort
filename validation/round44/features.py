"""Transfer the masked maximum to real pretrained feature tensors, outside the model."""
from pathlib import Path
from time import perf_counter
from statistics import median
import hashlib
import json
import os
import sys
import torch
from transformers import AutoModel
import metalport
from transfer import ROOT,DIR,OUT,CALLER


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    old=mode=='before'
    assert Path(metalport.__file__).resolve().parent==(ROOT/'.cache/round44/before' if old else ROOT)/'metalport'
    base=ROOT/'.cache/ports/minilm'
    hashes=json.loads((ROOT/'evidence/round22/results.json').read_bytes())['attention']['flash-minilm-source']['sha256']
    for name,digest in hashes.items():
        with (base/name).open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==digest
    DIR.mkdir(exist_ok=True)
    (DIR/'pool44.py').write_text(CALLER)
    sys.path.insert(0,str(DIR))
    model=AutoModel.from_pretrained(base,dtype=torch.float32,local_files_only=True,attn_implementation='sdpa').eval().to('mps')
    tokens=torch.randint(100,20000,(7,391),generator=torch.Generator().manual_seed(108)).to('mps')
    with metalport.enable('mps',root=DIR,placement='source' if old else mode) as active:
        import pool44
        x=model(input_ids=tokens).last_hidden_state.flatten().contiguous()
        assert x.is_mps and x.dtype==torch.float32 and x.isfinite().all()
        n=x.numel()
        m=(n+1023)//1024
        tail=-n%1024
        assert n>1048576 and tail>0
        ref=torch.nn.functional.pad(x.cpu(),(0,tail),value=-torch.inf).view(m,1024).amax(1)
        y=x.new_empty(m)
        errors=[]
        first=[]
        ms=[[],[]]
        for i in range(1 if old else 9):
            for j in (i%2,1-i%2):
                torch.mps.synchronize()
                start=perf_counter()
                if j:
                    pool44.largest[(m,)](x,y,n,1024)
                    out=y
                else:
                    out=torch.cat((x,x.new_full((tail,),-torch.inf))).view(m,1024).amax(1)
                torch.mps.synchronize()
                elapsed=(perf_counter()-start)*1000
                if not i:
                    first.append(elapsed)
                else:
                    ms[j].append(elapsed)
                assert out.is_mps
                mismatches=int((out.cpu()!=ref).sum())
                if j:
                    errors.append(mismatches)
                if not (j and old):
                    assert mismatches==0
        return dict(n=n,mode=mode,device='mps',fallback='0',groups=m,tail=tail,sha256=hashes,
                    input_digest=hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest(),errors=errors,
                    calls=dict(active.counts),first_ms=first,ms=ms,median_ms=None if old else list(map(median,ms)))


if __name__=='__main__':
    mode=sys.argv[1]
    data=run(mode)
    print(mode,data['n'],data['errors'],data['median_ms'])
    (OUT/('pool-'+mode+'.json')).write_text(json.dumps(data,allow_nan=False))
