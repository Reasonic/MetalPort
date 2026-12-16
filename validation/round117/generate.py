"""Measure cached Qwen generation after one shared 1,024-token native prefill."""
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
OUT=ROOT/'outputs/round117'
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
    tokens=Tokenizer.from_str(vocab.decode()).encode(doc.decode()).ids[:1025]
    assert len(tokens)==1025
    sync=torch.mps.synchronize
    t=perf_counter()
    model=AutoModelForCausalLM.from_pretrained(WEIGHT.parent,local_files_only=True,
                    dtype=dtype,attn_implementation='sdpa').eval().to('mps')
    prompt=torch.tensor([tokens],device='mps')
    original=lib.ALL_ATTENTION_FUNCTIONS
    sync()
    setup=perf_counter()-t
    t=perf_counter()
    prefix=model(input_ids=prompt[:,:-1],use_cache=True,logits_to_keep=1).past_key_values
    sync()
    prefill=perf_counter()-t

    def attention(module,q,k,v,mask,**kw):
        assert mask is None and kw['dropout']==0. and kw['sliding_window'] is None
        b,g,n,d=k.shape
        assert b==1 and q.size(2)==1 and k.shape==v.shape
        count=(n+15)//16
        if module.layer_idx==0:
            index=torch.arange(count-1,-1,-1,dtype=torch.int32,device='cpu')
            ptr=torch.tensor([0,count],device='cpu',dtype=torch.int32)
            last=torch.tensor([1+(n-1)%16],device='cpu',dtype=torch.int32)
            wrapper.plan(ptr,index,last,q.size(1),g,d,16,sm_scale=kw['scaling'],q_data_type=q.dtype)
        def page(x):
            dense=x.transpose(1,2).contiguous()
            padded=torch.nn.functional.pad(dense,(0,0,0,0,0,count*16-n),value=float('nan'))
            return padded.view(count,16,g,d).flip(0).contiguous()
        out=wrapper.run(q[:,:,0,:].contiguous(),(page(k),page(v)))
        assert out.is_mps and out.dtype==q.dtype
        return out[:,None],None

    def masked(module,q,k,v,mask,**kw):
        assert mask is None and q.size(2)==1
        valid=torch.ones((1,1,1,k.size(2)),dtype=torch.bool,device=q.device)
        return original['sdpa'](module,q,k,v,valid,**kw)

    def oracle(module,q,k,v,mask,**kw):
        assert mask is None and q.size(2)==1
        a,b,c=[t.cpu().double() for t in (q,k,v)]
        rep=a.size(1)//b.size(1)
        logits=(a@b.repeat_interleave(rep,1).transpose(-1,-2))*kw['scaling']
        out=logits.softmax(-1)@c.repeat_interleave(rep,1)
        return out.transpose(1,2).contiguous().to(q),None

    stats=[]
    counts=Counter()
    first={}
    variants=('native','masked','paged','dense')
    for step in range(8):
        order=([*variants[step%4:],*variants[:step%4]])
        if step==0:
            order.insert(0,'oracle')
        for name in order:
            # Hold different initialized allocations across prefill-cache
            # cloning and immediately release them before decode begins.
            pad=[torch.full((14,1024+i*7,64),float('nan') if step%2 else 0.,
                            device='mps',dtype=dtype) for i in range(step%4)]
            cache=copy.deepcopy(prefix)
            del pad
            assert cache.get_seq_length()==1024
            use=name in ('paged','dense')
            with metalport.enable('mps',root=HERE,placement=mode,external_sdpa=True) if use else nullcontext() as ctx:
                assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
                if name=='paged':
                    import batched104
                    wrapper=batched104.create('NHD')
                hook={'oracle':oracle,'paged':attention,'masked':masked}.get(name)
                with patch.object(lib,'ALL_ATTENTION_FUNCTIONS',{'sdpa':hook}) if hook else nullcontext():
                    x=prompt[:,-1:]
                    ids=[]
                    scores=[]
                    sync()
                    t=perf_counter()
                    for pos in range(8):
                        output=model(input_ids=x,past_key_values=cache,use_cache=True,logits_to_keep=1)
                        cache=output.past_key_values
                        x=output.logits[:,-1].argmax(-1,keepdim=True)
                        ids.append(x)
                        scores.append(output.logits[:,-1])
                    sync()
                    elapsed=1000*(perf_counter()-t)
                    assert all(cache.get_seq_length(i)==1032 for i in range(24))
                    assert all(t.is_mps for t in ids+scores)
                    sequence=torch.cat(ids,1)[0].tolist()
                    actual=(torch.stack(scores).cpu().float(),
                            torch.cat([v[:,:,1024:].flatten() for l in cache.layers
                                       for v in (l.keys,l.values)]).cpu().float())
                    finite=all(torch.isfinite(a).all().item() for a in actual)
                    if step==0:
                        first[name]=actual
                    errors=[float((a-b).norm()/b.norm()) for a,b in zip(actual,first['oracle'])] if finite else None
                    exact=all(torch.equal(a,b) for a,b in zip(actual,first[name]))
                    stats.append(dict(step=step,path=name,tokens=sequence,ms=elapsed,
                                      finite=finite,repeat=exact,errors=errors))
                if use:
                    counts.update(ctx.counts)
    assert lib.ALL_ATTENTION_FUNCTIONS is original and prefix.get_seq_length()==1024
    print('oracle',stats[0]['tokens'],dict(counts))
    for name in variants:
        group=[r for r in stats if r['path']==name]
        print(name,sum(r['finite'] for r in group),sum(r['repeat'] for r in group),
              sum(r['tokens']==stats[0]['tokens'] for r in group),group[0]['errors'],
              median(t['ms'] for t in group[1:]),flush=True)
    same=all(torch.equal(a,b) for a,b in zip(first['paged'],first['dense']))
    return dict(mode=mode,device='mps',dtype=str(dtype),fallback='0',setup=setup,prefill=prefill,
                stats=stats,same_paged=same,sha256=base['sha256'],calls=dict(counts))


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'qwen-{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
