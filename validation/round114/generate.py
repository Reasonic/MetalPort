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


def run(mode,diagnose=False,*,prompts=None):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen2 import modeling_qwen2 as lib
    base=json.loads((ROOT/'evidence/round52/results.json').read_bytes())['qwen-source']
    with WEIGHT.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==base['sha256']
    sync=torch.mps.synchronize
    t=perf_counter()
    model=AutoModelForCausalLM.from_pretrained(WEIGHT.parent,local_files_only=True,
                    dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('mps')
    prompt=torch.tensor(prompts if prompts is not None else [base['prompt'],[785,6722,3283,315,6323,374]],device='mps')
    original=lib.ALL_ATTENTION_FUNCTIONS
    sync()
    setup=perf_counter()-t

    def attention(module,q,k,v,mask,**kw):
        assert mask is None and kw['dropout']==0. and kw['sliding_window'] is None
        b,g,n,d=k.shape
        assert b==2 and q.size(0)==b and k.shape==v.shape
        count=(n+3)//4
        if module.layer_idx==0:
            index=torch.arange(b*count-1,-1,-1,dtype=torch.int32,device='cpu')
            ptr=torch.tensor([0,count,2*count],device='cpu',dtype=torch.int32)
            last=torch.tensor([1+(n-1)%4]*b,device='cpu',dtype=torch.int32)
            qp=torch.tensor([0,q.size(2),2*q.size(2)],device='cpu',dtype=torch.int32)
            allowed=torch.ones((q.size(2),n),dtype=torch.bool,device='mps').tril(n-q.size(2)).flatten()
            edges=torch.tensor([0,len(allowed),2*len(allowed)],dtype=torch.int32,device='mps')
            if j==1:
                options={'custom_mask':allowed.repeat(b)}
            else:
                packed,_=pre114.pack(allowed.repeat(b),edges,'little')
                options={'packed_custom_mask':packed}
            wrapper.plan(qp,ptr,index,last,q.size(1),g,d,4,causal=False,
                         sm_scale=kw['scaling'],q_data_type=q.dtype,**options)
        def page(x):
            dense=x.transpose(1,2).contiguous()
            padded=torch.nn.functional.pad(dense,(0,0,0,0,0,count*4-n),value=float('nan'))
            return padded.view(b*count,4,g,d).flip(0).contiguous()
        out=wrapper.run(q.transpose(1,2).reshape(-1,q.size(1),d).contiguous(),(page(k),page(v)))
        assert out.is_mps and out.dtype==q.dtype
        return out.view(b,q.size(2),q.size(1),d),None

    if diagnose:
        # Replay along the native BF16 trajectory. Compare the two attention
        # operators on exactly the same inputs, before the next layer runs.
        rows=[]
        def probe(module,q,k,v,mask,**kw):
            actual=original['sdpa'](module,q,k,v,mask,**kw)
            result,_=attention(module,q,k,v,mask,**kw)
            assert actual[0].shape==result.shape and actual[0].dtype==result.dtype
            a,b,c=[x.cpu().double() for x in (q,k,v)]
            n=a.size(2)
            visible=torch.ones((n,b.size(2)),device='cpu',dtype=torch.bool).tril(b.size(2)-n)
            repeat=a.size(1)//b.size(1)
            logits=a@b.repeat_interleave(repeat,1).transpose(-1,-2)*kw['scaling']
            gold=(logits.masked_fill(~visible,-torch.inf).softmax(-1)@c.repeat_interleave(repeat,1)).transpose(1,2)
            pair=[x.cpu() for x in (actual[0],result)]
            rows.append(dict(layer=module.layer_idx,length=b.size(2),elements=gold.numel(),
                             l2=[float((x.double()-gold).norm()/gold.norm()) for x in pair],
                             rounded_misses=[int((x!=gold.bfloat16()).sum()) for x in pair]))
            return actual
        # Independent greedy control. Keep the BF16 model on MPS and
        # explicitly evaluate only the tiny attention matrices in CPU FP64.
        def oracle(module,q,k,v,mask,**kw):
            assert mask is None and kw['dropout']==0. and kw['sliding_window'] is None
            a,b,c=[t.cpu().double() for t in (q,k,v)]
            repeat=a.size(1)//b.size(1)
            out=torch.nn.functional.scaled_dot_product_attention(
                a,b.repeat_interleave(repeat,1),c.repeat_interleave(repeat,1),
                is_causal=a.size(2)>1,scale=kw['scaling'])
            return out.transpose(1,2).contiguous().to(q),None
        with torch.inference_mode(),patch.object(lib,'ALL_ATTENTION_FUNCTIONS',{'sdpa':oracle}):
            ids=[]
            x=prompt
            cache=None
            for pos in range(8):
                y=model(input_ids=x,past_key_values=cache,use_cache=True,logits_to_keep=1)
                cache=y.past_key_values
                x=y.logits[:,-1].argmax(-1,keepdim=True)
                ids.append(x)
            oracle_ids=torch.cat(ids,1).tolist()
            print('FP64 attention',oracle_ids)
        j=2
        with metalport.enable('mps',root=HERE,placement=mode) as ctx:
            import pre114
            wrapper=pre114.create('NHD')
            x=prompt
            ids=[]
            cache=None
            with patch.object(lib,'ALL_ATTENTION_FUNCTIONS',{'sdpa':probe}):
                for pos in range(8):
                    y=model(input_ids=x,past_key_values=cache,use_cache=True,logits_to_keep=1)
                    cache=y.past_key_values
                    x=y.logits[:,-1].argmax(-1,keepdim=True)
                    ids.append(x)
            tokens=torch.cat(ids,1).tolist()
            print(mode,tokens,[sum(r['rounded_misses'][i] for r in rows) for i in (0,1)])
            return dict(mode=mode,device='mps',fallback='0',sha256=base['sha256'],tokens=tokens,oracle_tokens=oracle_ids,
                        calls=dict(ctx.counts),rows=rows)
    trials=[[],[],[]]
    counts=Counter()
    errors=[]
    for step in range(5):
        for j in [(step+k)%3 for k in range(3)]+([3] if step==0 else []):
            with metalport.enable('mps',root=HERE,placement=mode) if j else torch.inference_mode() as ctx:
                assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
                if j:
                    import pre114
                    wrapper=pre114.create('NHD')
                with patch.object(lib,'ALL_ATTENTION_FUNCTIONS',{'sdpa':attention} if j else original):
                    sync()
                    t=perf_counter()
                    x=prompt
                    ids=[]
                    scores=[]
                    cache=None
                    for pos in range(8):
                        output=model(input_ids=x,past_key_values=cache,use_cache=True,logits_to_keep=1)
                        cache=output.past_key_values
                        x=output.logits[:,-1].argmax(-1,keepdim=True)
                        ids.append(x)
                        if j==3:
                            x=forced[pos]
                        scores.append(output.logits[:,-1].float())
                    sync()
                    if j!=3:
                        trials[j].append(1000*(perf_counter()-t))
                    tokens=torch.cat(ids,1).tolist()
                    assert all(cache.get_seq_length(i)==prompt.size(1)+7 for i in range(24))
                    assert all(t.is_mps for t in ids+scores)
                    actual=(torch.stack(scores).cpu(),torch.cat([v.float().flatten() for l in cache.layers
                                                               for v in (l.keys,l.values)]).cpu())
                    if j==0:
                        if not step:
                            ref=actual
                            expected=tokens
                            forced=ids
                        assert tokens==expected
                    elif j==3:
                        matched=[float((y-x).norm()/x.norm()) for x,y in zip(ref,actual)]
                        teacher=tokens
                        print('native',expected,'greedy',generated,'fixed inputs',teacher,matched)
                    else:
                        if not step and j==1:
                            boolean=actual
                            generated=tokens
                        assert tokens==generated and all(torch.equal(a,b) for a,b in zip(boolean,actual))
                        if j==2:
                            errors.append([float((y-x).norm()/x.norm()) for x,y in zip(ref,actual)])
                if j:
                    counts.update(ctx.counts)
    assert lib.ALL_ATTENTION_FUNCTIONS is original
    print(mode,[median(t[1:]) for t in trials],errors[-1],dict(counts))
    return dict(mode=mode,device='mps',fallback='0',inference_both=True,setup=setup,first=[s.pop(0) for s in trials],
                warm=trials,median=list(map(median,trials)),errors=errors,tokens=generated,native_tokens=expected,prompts=prompt.tolist(),
                boolean_exact=True,fixed_input_l2=matched,fixed_input_tokens=teacher,
                sha256=base['sha256'],calls=dict(counts))


if __name__=='__main__':
    mode=sys.argv[1]
    diagnose=sys.argv[2:]==['diagnose']
    name='probe' if diagnose else 'qwen'
    (OUT/f'{name}-{mode}.json').write_text(json.dumps(run(mode,diagnose),indent=2,allow_nan=False)+'\n')
