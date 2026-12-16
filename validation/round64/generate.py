"""Exercise the original Liger packed host launch in a pretrained Qwen model."""
import ast
import hashlib
import json
import os
import sys
import tarfile
from statistics import median
from time import perf_counter

import torch
import torch.nn.functional as F
import metalport
from measure import ROOT,DEST,OUT,extract


def caller():
    info=extract()
    code=['import torch\n',(DEST/'gated.py').read_text()]
    prefix=f"Liger-Kernel-{info['revision']}/src/liger_kernel/ops/"
    with tarfile.open(ROOT/'.cache/round48/liger.tar.gz') as arc:
        for name,defs in [('utils',['is_hip','calculate_settings']),
                          ('swiglu',['swiglu_fused_gate_up_forward','swiglu_fused_gate_up_backward'])]:
            src=arc.extractfile(prefix+name+'.py').read().decode()
            lines=src.splitlines(keepends=True)
            for fn in ast.parse(src).body:
                if isinstance(fn,ast.FunctionDef) and fn.name in defs:
                    assert not fn.decorator_list
                    code.append(''.join(lines[fn.lineno-1:fn.end_lineno]))
    assert len(code)==6
    p=DEST/'launch64.py'
    p.write_text('\n'.join(code))
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Packed(torch.nn.Module):
    def __init__(self,mlp):
        super().__init__()
        assert mlp.gate_proj.bias is None and mlp.up_proj.bias is None
        self.register_buffer('combined',torch.cat((mlp.gate_proj.weight,mlp.up_proj.weight)))
        self.down=mlp.down_proj
        self.launch=None

    def forward(self,x):
        y=F.linear(x,self.combined)
        if self.launch is None:
            a,b=y.chunk(2,-1)
            hidden=F.silu(a)*b
        else:
            _,hidden=self.launch(y)
        return self.down(hidden)


def run(mode):
    from transformers import AutoModelForCausalLM
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    code_hash=caller()
    sys.path.insert(0,str(DEST))
    base=json.loads((ROOT/'evidence/round52/results.json').read_bytes())['qwen-source']
    path=ROOT/'.cache/ports/qwen'
    with (path/'model.safetensors').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==base['sha256']
    sync=torch.mps.synchronize
    with metalport.enable('mps',root=DEST,placement=mode) as ctx:
        import launch64
        t=perf_counter()
        model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.float32,
                                                  attn_implementation='sdpa').eval().to('mps')
        assert model.config.hidden_act=='silu'
        prompt=torch.tensor([base['prompt']],device='mps')
        orig=[layer.mlp for layer in model.model.layers]
        assert len(orig)==24
        sync()
        load_s=perf_counter()-t
        t=perf_counter()
        packed=[Packed(mlp).eval() for mlp in orig]
        sync()
        pack_s=perf_counter()-t
        timings=[[],[],[]]
        errors=[0.,0.,0.]
        for i in range(7):
            for j in range(3):
                slot=(i+j)%3
                for k,layer in enumerate(model.model.layers):
                    layer.mlp=orig[k] if slot==0 else packed[k]
                    packed[k].launch=launch64.swiglu_fused_gate_up_forward if slot==2 else None
                cache=None
                ids=[]
                logits=[]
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
                timings[slot].append(1000*(perf_counter()-t))
                assert all(t.is_mps for t in ids+logits)
                tokens=torch.cat(ids,1)[0].tolist()
                assert tokens==base['generated'],tokens
                y=torch.stack(logits).cpu()
                if i==0 and slot==0:
                    gold=y
                err=float((y-gold).norm()/gold.norm())
                assert err<1e-4,err
                errors[slot]=max(errors[slot],err)
        assert ctx.counts['triton.rows/packed_metal']==7*8*24
        return dict(mode=mode,device='mps',fallback='0',tokens=tokens,sha256=base['sha256'],
                    relative_l2=errors,model_load_s=load_s,pack_s=pack_s,caller_sha256=code_hash,
                    first_ms=[v[0] for v in timings],warm_ms=[v[1:] for v in timings],
                    median_ms=[median(v[1:]) for v in timings],calls=dict(ctx.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    r=run(mode)
    print(mode,r['median_ms'],r['relative_l2'],r['tokens'],flush=True)
    (OUT/f'generate-{mode}.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
