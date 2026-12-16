"""Transfer an upstream RMS kernel to all 49 normalizations during Qwen generation."""
import hashlib
import json
import os
import sys
from statistics import median
from time import perf_counter

import torch
import metalport
from extract import DIR as DEST,OUT,ROOT,extract


class Normalized(torch.nn.Module):
    def __init__(self,layer,op):
        super().__init__()
        self.weight=layer.weight
        self.eps=layer.variance_epsilon
        self.op=op

    def forward(self,x):
        v=x.view(-1,x.shape[-1])
        count,width=v.shape
        y=torch.empty_like(v)
        stats=torch.empty(count,device=v.device,dtype=torch.float32)
        self.op[(count,)](y,v,self.weight,stats,width,width,1,1,width,self.eps,False,
                          1<<(width-1).bit_length(),num_warps=4)
        return y.view_as(x)


def run(mode):
    from transformers import AutoModelForCausalLM
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    _,digest=extract()
    sys.path.insert(0,str(DEST))
    base=json.loads((ROOT/'evidence/round52/results.json').read_bytes())['qwen-source']
    path=ROOT/'.cache/ports/qwen'
    with (path/'model.safetensors').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==base['sha256']
    sync=torch.mps.synchronize
    with metalport.enable('mps',root=DEST,placement=mode) as ctx:
        import norm72
        t=perf_counter()
        model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.float32,
                                                  attn_implementation='sdpa').eval().to('mps')
        prompt=torch.tensor([base['prompt']],device='mps')
        from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm
        substitutions=[]
        for name,layer in model.named_modules():
            if isinstance(layer,Qwen2RMSNorm):
                path,key=name.rsplit('.',1)
                substitutions.append((model.get_submodule(path),key,layer,
                                      Normalized(layer,norm72._rms_layernorm_forward).eval()))
        assert len(substitutions)==49
        sync()
        load=perf_counter()-t
        samples=[[],[]]
        errors=[0.,0.]
        for i in range(7):
            for j in (i%2,1-i%2):
                for parent,key,orig,new in substitutions:
                    setattr(parent,key,(orig,new)[j])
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
                rel=float((y-gold).norm()/gold.norm())
                assert rel<1e-4,rel
                errors[j]=max(errors[j],rel)
        assert ctx.counts['triton.rms/metal']==49*8*7
        return dict(mode=mode,device='mps',fallback='0',tokens=tokens,weights=base['sha256'],
                    source=digest,relative_l2=errors,load_s=load,first_ms=[s[0] for s in samples],
                    warm_ms=[s[1:] for s in samples],median_ms=[median(s[1:]) for s in samples],calls=dict(ctx.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    r=run(mode)
    print(mode,r['median_ms'],r['relative_l2'],r['tokens'],flush=True)
    (OUT/f'generate-{mode}.json').write_text(json.dumps(r,indent=2,allow_nan=False)+chr(10))
