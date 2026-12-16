"""Measure a fixed eight-token Qwen suffix after one shared 4,096-token native prefill."""
from collections import Counter
from contextlib import nullcontext
import copy
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import torch
import metalport

from validation.round104.measure import HERE

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round119'
WEIGHT=ROOT/'.cache/ports/qwen/model.safetensors'


@torch.inference_mode()
def run(mode,dtype=torch.bfloat16):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen2 import modeling_qwen2 as lib
    base=json.loads((ROOT/'evidence/round52/results.json').read_bytes())['qwen-source']
    with WEIGHT.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==base['sha256']
    doc=subprocess.check_output(['git','show','ca5d8cd:README.md'],cwd=ROOT)
    assert hashlib.sha256(doc).hexdigest()=='bea230826d6f935d680c2fb45e1cd4445e6ad80f5a246219cc3a921ed20478c2'
    vocab=(WEIGHT.parent/'tokenizer.json').read_bytes()
    assert hashlib.sha256(vocab).hexdigest()=='c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'
    tokens=(Tokenizer.from_str(vocab.decode()).encode(doc.decode()).ids*4)[:4104]
    assert len(tokens)==4104
    sync=torch.mps.synchronize
    t=perf_counter()
    model=AutoModelForCausalLM.from_pretrained(WEIGHT.parent,local_files_only=True,
                    dtype=dtype,attn_implementation='sdpa').eval().to('mps')
    prompt=torch.tensor([tokens],device='mps')
    sync()
    setup=perf_counter()-t
    t=perf_counter()
    prefix=model(input_ids=prompt[:,:4096],use_cache=True,logits_to_keep=1).past_key_values
    sync()
    prefill=perf_counter()-t

    from metalport.hf_attention import register
    backend=register()
    assert register()==backend

    def oracle(module,q,k,v,mask,**kw):
        a,b,c=[t.cpu().double() for t in (q,k,v)]
        assert torch.equal(mask.cpu()[0,0],torch.ones((8,4104),dtype=torch.bool,device='cpu').tril(4096))
        scores=(a@b.repeat_interleave(7,1).transpose(-1,-2))*kw['scaling']
        out=scores.masked_fill(~mask.cpu(),-float('inf')).softmax(-1)@c.repeat_interleave(7,1)
        return out.transpose(1,2).contiguous().to(q),None

    stats=[]
    counts=Counter()
    first={}
    for step in range(8):
        order=['stock','grouped']
        if step%2:
            order.reverse()
        if not step:
            order.insert(0,'oracle')
        for name in order:
            cache=copy.deepcopy(prefix)
            assert cache.get_seq_length()==4096
            scope=metalport.enable('mps',root=HERE,placement=mode,external_sdpa=True) if name=='grouped' else nullcontext()
            model.set_attn_implementation(backend if name=='grouped' else 'sdpa')
            hook=oracle if name=='oracle' else None
            with scope as ctx:
                with patch.object(lib,'ALL_ATTENTION_FUNCTIONS',{'sdpa':hook}) if hook else nullcontext():
                    sync()
                    t=perf_counter()
                    output=model(input_ids=prompt[:,4096:],past_key_values=cache,use_cache=True)
                    sync()
                    elapsed=1000*(perf_counter()-t)
                    assert output.logits.is_mps and output.logits.shape[1]==8
                    if ctx:
                        counts.update(ctx.counts)
            assert all(cache.get_seq_length(i)==4104 for i in range(24))
            actual=(output.logits.cpu().float(),torch.cat([v[:,:,4096:].flatten() for l in cache.layers
                              for v in (l.keys,l.values)]).cpu().float())
            assert all(torch.isfinite(z).all() for z in actual)
            if not step:
                first[name]=actual
            errors=[float((a-b).norm()/b.norm()) for a,b in zip(actual,first['oracle'])]
            repeat=all(torch.equal(a,b) for a,b in zip(actual,first[name]))
            stats.append(dict(path=name,ms=elapsed,tokens=actual[0][0].argmax(-1).tolist(),errors=errors,repeat=repeat))
    print(mode,stats[:3],dict(counts),[median(t['ms'] for t in stats[3:] if t['path']==n) for n in order])
    return dict(mode=mode,device='mps',dtype=str(dtype),fallback='0',setup=setup,prefill=prefill,
                stats=stats,sha256=base['sha256'],calls=dict(counts))


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'qwen-{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
