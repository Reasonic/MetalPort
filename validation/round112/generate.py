"""Exercise the upstream CUDA addition on Qwen residuals in a scoped hook."""
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import os
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

import torch
import metalport
from measure import HERE,ROOT,OUT

WEIGHT=ROOT/'.cache/ports/qwen/model.safetensors'


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    from transformers import AutoModelForCausalLM
    base=json.loads((ROOT/'evidence/round52/results.json').read_bytes())['qwen-source']
    with WEIGHT.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==base['sha256']
    sync=torch.mps.synchronize
    t=perf_counter()
    model=AutoModelForCausalLM.from_pretrained(WEIGHT.parent,local_files_only=True,
                    dtype=torch.float32,attn_implementation='sdpa').eval().to('mps')
    prompt=torch.tensor([base['prompt']],device='mps')
    original=torch.Tensor.__add__
    sync()
    setup=perf_counter()-t

    hits=0
    def residual(a,b):
        nonlocal hits
        if (isinstance(b,torch.Tensor) and a.ndim==3 and a.shape==b.shape and a.shape[0]==1
                and a.size(-1)==model.config.hidden_size and a.is_mps and b.is_mps):
            assert a.dtype==b.dtype==torch.float32
            hits+=1
            result=add(a.contiguous(),b.contiguous())
            assert result.is_mps and result.shape==a.shape
            return result
        return original(a,b)

    trials=[[],[]]
    counts=Counter()
    errors=[]
    for step in range(5):
        for j in (step%2,1-step%2):
            with metalport.enable('mps',root=HERE,placement=mode) if j else torch.inference_mode() as ctx:
                assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
                if j:
                    from model_new_ex_add import ModelNew
                    add=ModelNew().eval()
                with patch.object(torch.Tensor,'__add__',residual) if j else nullcontext():
                    sync()
                    t=perf_counter()
                    x=prompt
                    ids=[]
                    scores=[]
                    cache=None
                    for _ in range(8):
                        output=model(input_ids=x,past_key_values=cache,use_cache=True,logits_to_keep=1)
                        cache=output.past_key_values
                        x=output.logits[:,-1].argmax(-1,keepdim=True)
                        ids.append(x)
                        scores.append(output.logits[0,-1])
                    sync()
                    trials[j].append(1000*(perf_counter()-t))
                    assert torch.cat(ids,1)[0].tolist()==base['generated']
                    assert all(cache.get_seq_length(i)==prompt.size(1)+7 for i in range(24))
                    assert all(t.is_mps for t in ids+scores)
                    actual=(torch.stack(scores).cpu(),torch.cat([v.flatten() for l in cache.layers
                                                               for v in (l.keys,l.values)]).cpu())
                    if not j and not step:
                        ref=actual
                    if j:
                        error=[float((y-x).norm()/x.norm()) for x,y in zip(ref,actual)]
                        assert max(error)<1e-4,error
                        errors.append(error)
                if j:
                    counts.update(ctx.counts)
    assert torch.Tensor.__add__ is original
    assert hits==5*8*24*2,hits
    print(mode,[median(t[1:]) for t in trials],errors[-1],dict(counts))
    return dict(mode=mode,device='mps',fallback='0',inference_both=True,setup=setup,first=[s.pop(0) for s in trials],
                warm=trials,median=list(map(median,trials)),errors=errors,tokens=base['generated'],
                sha256=base['sha256'],hits=hits,calls=dict(counts))


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'qwen-{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
