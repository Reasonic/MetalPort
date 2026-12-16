"""End-to-end attention substitution. Fresh process per model and placement."""
from contextlib import nullcontext
from types import SimpleNamespace
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
from transformers import AutoModel, AutoModelForCausalLM, AttentionInterface, __version__
import metalport

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def run(model_name, placement, backend):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    base = ROOT/'.cache/ports'/model_name
    target = ROOT/'outputs/round22'/f'{backend}-{model_name}-{placement}.json'
    is_lm = model_name=='qwen'
    layers = 24 if is_lm else 6
    start = perf_counter()
    cls = AutoModelForCausalLM if is_lm else AutoModel
    model = cls.from_pretrained(base,dtype=torch.float32,local_files_only=True,
                                attn_implementation='sdpa').eval().to('mps')
    assert all(t.device.type=='mps' for t in model.parameters())
    sync = torch.mps.synchronize
    sync()
    setup = perf_counter()-start
    name = 'probe_'+backend
    rows = []
    with metalport.enable("mps",root=HERE,placement=placement) as active:
        import backends
        AttentionInterface.register(name,getattr(backends,backend))
        class EncoderProbe(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if func is torch.nn.functional.scaled_dot_product_attention:
                    assert kwargs['attn_mask'] is None and not kwargs['is_causal'] and not kwargs['dropout_p']
                    module = SimpleNamespace(training=False,is_causal=False)
                    return getattr(backends,backend)(module,*args)[0].transpose(1,2)
                return func(*args, **(kwargs or {}))
        for batch,length in ([(1,9),(1,77),(1,161)] if is_lm else [(3,13),(2,73),(1,191)]):
            tokens = torch.randint(100,20000,(batch,length),generator=torch.Generator().manual_seed(108)).to('mps')
            def invoke(which):
                model.config._attn_implementation = (name if which and is_lm else 'sdpa')
                sync()
                t = perf_counter()
                with EncoderProbe() if which and not is_lm else nullcontext():
                    out = model(input_ids=tokens,**({'use_cache':False} if is_lm else {}))[0]
                sync()
                elapsed = 1000*(perf_counter()-t)
                assert out.device.type=='mps' and out.dtype==torch.float32
                return out, elapsed
            before = dict(active.counts)
            a = invoke(0)[0]
            b = invoke(1)[0]
            assert a.isfinite().all() and b.isfinite().all()
            delta = (a-b).abs()
            row = dict(shape=list(tokens.shape),max_abs=delta.max().item(),mae=delta.mean().item(),
                       relative_l2=(delta.norm()/a.norm()).item(),ms=[[],[]])
            if is_lm:
                row['same_top1'] = int((a.argmax(-1)==b.argmax(-1)).sum())
            else:
                row['min_cosine'] = torch.cosine_similarity(a,b,dim=-1).min().item()
            assert row['relative_l2']<1e-4
            for i in range(6):
                for which in [i%2,1-i%2]:
                    y,ms = invoke(which)
                    row['ms'][which].append(ms)
                    torch.testing.assert_close(y,b if which else a,rtol=1e-5,atol=1e-5)
            row['median_ms'] = list(map(median,row['ms']))
            row['calls'] = {k:v-before.get(k,0) for k,v in active.counts.items() if v!=before.get(k,0)}
            assert any(v==7*layers for v in row['calls'].values()),row
            rows.append(row)
            print(target.name,row['shape'],row['median_ms'],row['relative_l2'],row['calls'],flush=True)
    target.write_text(json.dumps(dict(checkpoint=model_name,placement=placement,backend=backend,
        torch=torch.__version__,transformers=__version__,fallback='0',device='mps',load_s=setup,
        sha256={f:digest(base/f) for f in ('config.json','model.safetensors')},rows=rows),
        indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(*sys.argv[1:])
