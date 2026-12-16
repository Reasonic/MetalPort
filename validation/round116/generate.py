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
from metalport import infer_paged
from validation.round104.measure import HERE

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round116'
WEIGHT=ROOT/'.cache/ports/qwen/model.safetensors'


@torch.inference_mode()
def run(mode,dtype,stress=False):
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

    # Avoid the known allocation-sensitive unmasked long-cache path in
    # BF16. The implementation is still the native Transformers SDPA call.
    def masked(module,q,k,v,mask,**kw):
        assert mask is None and q.size(2)==1
        valid=torch.ones((1,1,1,k.size(2)),dtype=torch.bool,device=q.device)
        return original['sdpa'](module,q,k,v,valid,**kw)

    trials=[[],[],[]]
    counts=Counter()
    errors=[[],[]]
    repeats=[]
    generated=[]
    references=[]
    diagnostic=[]
    for step in range(10 if stress else 5):
        for j in [(step+i)%3 for i in range(3)]+([3] if stress else []):
            cache=copy.deepcopy(prefix)
            assert cache.get_seq_length()==1024
            paged=j in (1,2)
            with metalport.enable('mps',root=HERE,placement=mode) if paged else nullcontext() as ctx:
                assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
                if paged:
                    import batched104
                    wrapper=batched104.create('NHD')
                routing=patch.object(infer_paged,'_intervals',lambda *args:1) if j==1 else nullcontext()
                control={'sdpa':masked} if j==0 and dtype==torch.bfloat16 else original
                with routing,patch.object(lib,'ALL_ATTENTION_FUNCTIONS',{'sdpa':attention} if paged else control):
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
                    if not stress:
                        trials[j].append(1000*(perf_counter()-t))
                    assert all(cache.get_seq_length(i)==1032 for i in range(24))
                    assert all(t.is_mps for t in ids+scores)
                    sequence=torch.cat(ids,1)[0].tolist()
                    # Exclude the identical 1,024-token prefix from cache errors.
                    actual=(torch.stack(scores).cpu().float(),
                            torch.cat([v[:,:,1024:].flatten() for l in cache.layers
                                       for v in (l.keys,l.values)]).cpu().float())
                    if stress:
                        diagnostic.append(dict(step=step,path=j,tokens=sequence,
                            finite=all(torch.isfinite(a).all().item() for a in actual),
                            digest=[hashlib.sha256(a.numpy().tobytes()).hexdigest() for a in actual]))
                        continue
                    if not step:
                        generated.append(sequence)
                        references.append(actual)
                    repeats.append(dict(step=step,path=j,tokens=sequence,
                                        exact=[torch.equal(a,b) for a,b in zip(references[j],actual)],
                                        l2=[float((a-b).norm()/b.norm()) for a,b in zip(references[j],actual)]))
                    assert all(torch.isfinite(a).all() for a in actual),(step,j,sequence)
                    if j:
                        errors[j-1].append([float((y-x).norm()/x.norm()) for x,y in zip(references[0],actual)])
                if j:
                    counts.update(ctx.counts)
    assert lib.ALL_ATTENTION_FUNCTIONS is original and prefix.get_seq_length()==1024
    if stress:
        for j in range(4):
            group=[v for v in diagnostic if v['path']==j]
            print(mode,j,'finite',sum(v['finite'] for v in group),'variants',len({tuple(v['digest']) for v in group}))
        return dict(mode=mode,dtype=str(dtype),device='mps',fallback='0',rows=diagnostic)
    delta=[float((y-x).norm()/x.norm()) for x,y in zip(references[1],references[2])]
    print(mode,dtype,[median(s[1:]) for s in trials],generated,errors[1][0],delta,dict(counts))
    return dict(mode=mode,device='mps',dtype=str(dtype),fallback='0',setup=setup,prefill=prefill,
                first=[s.pop(0) for s in trials],warm=trials,median=list(map(median,trials)),
                errors=errors,delta=delta,tokens=generated,repeats=repeats,sha256=base['sha256'],calls=dict(counts))


if __name__=='__main__':
    mode=sys.argv[1]
    if sys.argv[2:]==['stress']:
        result=run(mode,torch.bfloat16,True)
        (OUT/f'stress-{mode}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        sys.exit()
    for name in ('bfloat16','float32'):
        result=run(mode,getattr(torch,name))
        (OUT/f'qwen-{name}-{mode}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
