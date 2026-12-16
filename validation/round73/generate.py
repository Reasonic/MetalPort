"""Run the native Apple backend of Unsloth as an independent control."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round73'


def run(backend):
    assert backend in ('unsloth','mlx','source','dynamic')
    assert os.environ['HF_HUB_OFFLINE']=='1' and os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    base=json.loads((ROOT/'evidence/round52/results.json').read_bytes())['qwen-source']
    path=ROOT/'.cache/ports/qwen'
    with (path/'model.safetensors').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==base['sha256']
    t=perf_counter()
    if backend!='mlx':
        from unsloth import FastLanguageModel
        import unsloth
        assert unsloth._IS_MLX
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import generate_step
    from mlx.utils import tree_flatten
    assert mx.default_device().type==mx.gpu
    setup=perf_counter()-t
    t=perf_counter()
    if backend!='mlx':
        model,tok=FastLanguageModel.from_pretrained(model_name=str(path),dtype='float32',
                   load_in_4bit=False,max_seq_length=128,text_only=True,local_files_only=True)
        FastLanguageModel.for_inference(model)
    else:
        model,tok=load(str(path))
        model.set_dtype(mx.float32)
    model.eval()
    params=tree_flatten(model.parameters())
    assert len(params)>100 and all(p.dtype==mx.float32 for k,p in params)
    mx.eval(model.parameters())
    mx.synchronize()
    load_s=perf_counter()-t
    print(backend,type(model).__module__,len(params),load_s,flush=True)
    stamps=[]
    prompt=mx.array(base['prompt'])
    for _ in range(7):
        mx.synchronize()
        t=perf_counter()
        ids=[int(token) for token,probs in generate_step(prompt,model,max_tokens=8)]
        mx.synchronize()
        stamps.append(1000*(perf_counter()-t))
        assert ids==base['generated'],ids
    versions={p:importlib.metadata.version(p) for p in ('mlx','mlx-lm','transformers','unsloth','unsloth_zoo')}
    return dict(backend=backend,versions=versions,device='mlx.gpu',dtype='float32',weight=base['sha256'],
                tokens=ids,arrays=len(params),module=type(model).__module__,setup_s=setup,load_s=load_s,
                first_ms=stamps[0],warm_ms=stamps[1:],median_ms=median(stamps[1:]))


if __name__=='__main__':
    if sys.argv[1] in ('source','dynamic'):
        import metalport
        with metalport.enable('mps',root=Path(__file__).resolve().parent,placement=sys.argv[1]) as ctx:
            rec=run(sys.argv[1])
            rec['calls']=dict(ctx.counts)
    else:
        rec=run(sys.argv[1])
    print(rec)
    (OUT/f'{sys.argv[1]}.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
