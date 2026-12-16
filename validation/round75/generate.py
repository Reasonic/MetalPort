"""Test the paged operator wrappers in one layer of a real Qwen decode."""
import hashlib
import json
import os
import sys
from statistics import median
from time import perf_counter

import torch
import metalport
from extract import DEST,OUT,ROOT,extract


class PageDecode(torch.nn.Module):
    def __init__(self,layer,ops):
        super().__init__()
        self.layer=layer
        self.ops=ops
        self.table=torch.tensor([[1,0]],dtype=torch.int32,device='mps')
        self.slots=torch.tensor([*range(8,16),*range(8)],device='mps')
        self.unit=torch.tensor(1.,device='mps')
        self.sums=torch.empty((1,14,1),device="mps")
        self.peaks=torch.empty_like(self.sums)
        self.tmp=torch.empty((1,14,1,64),device="mps")
        self.keys=torch.empty((2,2,16,8,4),device='mps')
        self.values=torch.empty((2,2,64,8),device='mps')
        self.size=0

    def append(self,k,v):
        end=self.size+k.size(2)
        assert k.shape==v.shape==(1,2,end-self.size,64) and end<=16
        self.ops.reshape_and_cache(k[0].transpose(0,1).contiguous(),v[0].transpose(0,1).contiguous(),
                                   self.keys,self.values,self.slots[self.size:end],'auto',self.unit,self.unit)
        self.size=end

    def forward(self,hidden_states,position_embeddings,attention_mask,past_key_values,cache_position,**kwargs):
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
        layer=self.layer
        if hidden_states.size(1)>1:
            self.size=0
            output=layer(hidden_states=hidden_states,position_embeddings=position_embeddings,
                         attention_mask=attention_mask,past_key_values=past_key_values,
                         cache_position=cache_position,**kwargs)
            full=past_key_values.layers[layer.layer_idx]
            self.append(full.keys,full.values)
            return output
        assert hidden_states.shape==(1,1,896) and attention_mask is None and layer.sliding_window is None
        def project(proj):
            return proj(hidden_states).view(1,1,-1,64).transpose(1,2)
        q,k=apply_rotary_pos_emb(project(layer.q_proj),project(layer.k_proj),*position_embeddings)
        v=project(layer.v_proj)
        self.append(k,v)
        past_key_values.update(k,v,layer.layer_idx,{'cache_position':cache_position})
        query=q[0].transpose(0,1).contiguous()
        out=torch.empty_like(query)
        sizes=torch.tensor([self.size],dtype=torch.int32,device='mps')
        self.ops.paged_attention_v2(out,self.sums,self.peaks,self.tmp,query,self.keys,self.values,2,layer.scaling,self.table,
                                    sizes,8,self.size,None,'auto',self.unit,self.unit)
        return layer.o_proj(out.view_as(hidden_states)),None


def run(mode):
    from transformers import AutoModelForCausalLM
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    digest=extract()
    sys.path.insert(0,str(DEST))
    base=json.loads((ROOT/'evidence/round52/results.json').read_bytes())['qwen-source']
    path=ROOT/'.cache/ports/qwen'
    with (path/'model.safetensors').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==base['sha256']
    sync=torch.mps.synchronize
    with metalport.enable('mps',root=DEST,placement=mode) as ctx:
        import partition75
        t=perf_counter()
        model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.float32,
                                                  attn_implementation='sdpa').eval().to('mps')
        prompt=torch.tensor([base['prompt']],device='mps')
        last=model.model.layers[-1]
        full=last.self_attn
        paged=PageDecode(full,partition75).eval()
        sync()
        load=perf_counter()-t
        samples=[[],[]]
        errors=[0.,0.]
        for i in range(7):
            for j in (i%2,1-i%2):
                last.self_attn=(full,paged)[j]
                cache=None
                logits=[]
                ids=[]
                x=prompt
                sync()
                t=perf_counter()
                for _ in range(8):
                    result=model(input_ids=x,past_key_values=cache,use_cache=True,logits_to_keep=1)
                    cache=result.past_key_values
                    logits.append(result.logits[0,-1])
                    x=result.logits[:,-1].argmax(-1,keepdim=True)
                    ids.append(x)
                sync()
                samples[j].append(1000*(perf_counter()-t))
                assert all(t.is_mps for t in ids+logits)
                tokens=torch.cat(ids,1)[0].tolist()
                assert tokens==base['generated']
                y=torch.stack(logits).cpu()
                if not i and not j:
                    gold=y
                if j:
                    assert paged.size==13
                rel=float((y-gold).norm()/gold.norm())
                assert rel<1e-4,rel
                errors[j]=max(errors[j],rel)
        assert ctx.counts['paged_cache/attention_v2']==49 and ctx.counts['paged_cache/write']==56
        return dict(mode=mode,device='mps',fallback='0',tokens=tokens,weights=base['sha256'],
                    sha256=digest,relative_l2=errors,load_s=load,first_ms=[s[0] for s in samples],
                    warm_ms=[s[1:] for s in samples],median_ms=[median(s[1:]) for s in samples],calls=dict(ctx.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    if mode.startswith('staged-'):
        from unittest.mock import patch
        with patch('metalport.paged_ops._fused',return_value=False):
            r=run(mode.removeprefix('staged-'))
    else:
        r=run(mode)
    print(mode,r['median_ms'],r['relative_l2'],r['tokens'],flush=True)
    (OUT/(mode.replace('staged-','staged-generate-')+'.json' if mode.startswith('staged-') else f'generate-{mode}.json')).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
