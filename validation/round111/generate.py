"""Paged attention throughout Qwen prompt prefill and decode. Include cache repacking in timings."""
from collections import Counter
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
    from transformers.models.qwen2 import modeling_qwen2 as lib
    base=json.loads((ROOT/'evidence/round52/results.json').read_bytes())['qwen-source']
    with WEIGHT.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==base['sha256']
    sync=torch.mps.synchronize
    t=perf_counter()
    model=AutoModelForCausalLM.from_pretrained(WEIGHT.parent,local_files_only=True,
                    dtype=torch.float32,attn_implementation='sdpa').eval().to('mps')
    prompt=torch.tensor([base['prompt']],device='mps')
    original=lib.ALL_ATTENTION_FUNCTIONS
    sync()
    setup=perf_counter()-t

    def attention(module,q,k,v,mask,**kw):
        assert mask is None and kw['dropout']==0. and kw['sliding_window'] is None
        b,g,n,d=k.shape
        assert b==1 and q.size(0)==1 and k.shape==v.shape
        count=(n+3)//4
        if module.layer_idx==0:
            index=torch.arange(count-1,-1,-1,dtype=torch.int32,device='cpu')
            ptr=torch.tensor([0,count],device='cpu',dtype=torch.int32)
            last=torch.tensor([1+(n-1)%4],device='cpu',dtype=torch.int32)
            qp=torch.tensor([0,q.size(2)],device='cpu',dtype=torch.int32)
            allowed=torch.ones((q.size(2),n),dtype=torch.bool,device='mps').tril(n-q.size(2)).flatten()
            if q.size(2)>1:
                from metalport.infer_attention import packbits
                options={'packed_custom_mask':packbits(allowed,'little')}
            else:
                options={'custom_mask':allowed}
            wrapper.plan(qp,ptr,index,last,q.size(1),g,d,4,causal=False,
                         sm_scale=kw['scaling'],q_data_type=q.dtype,**options)
        def page(x):
            dense=x.transpose(1,2).contiguous()
            padded=torch.nn.functional.pad(dense,(0,0,0,0,0,count*4-n),value=float('nan'))
            return padded.view(count,4,g,d).flip(0).contiguous()
        out=wrapper.run(q[0].transpose(0,1).contiguous(),(page(k),page(v)))
        assert out.is_mps and out.dtype==q.dtype
        return out[None],None

    trials=[[],[]]
    counts=Counter()
    errors=[]
    for step in range(5):
        for j in (step%2,1-step%2):
            with metalport.enable('mps',root=HERE,placement=mode) if j else torch.inference_mode() as ctx:
                assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
                if j:
                    import prefill107
                    wrapper=prefill107.create('NHD')
                with patch.object(lib,'ALL_ATTENTION_FUNCTIONS',{'sdpa':attention} if j else original):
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
    assert lib.ALL_ATTENTION_FUNCTIONS is original
    print(mode,[median(t[1:]) for t in trials],errors[-1],dict(counts))
    return dict(mode=mode,device='mps',fallback='0',inference_both=True,setup=setup,first=[s.pop(0) for s in trials],
                warm=trials,median=list(map(median,trials)),errors=errors,tokens=base['generated'],
                sha256=base['sha256'],calls=dict(counts))


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'qwen-{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
