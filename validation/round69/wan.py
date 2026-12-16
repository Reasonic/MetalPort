"""Matched first denoising step, before decoding or scheduler error can accumulate."""
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
import numpy as np
from safetensors.torch import load_file,save_file
import diffusers
from diffusers import WanTransformer3DModel,UniPCMultistepScheduler
from fixtures import GUIDE

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round69'
DIR=ROOT/'.cache/round69/src'
PRIOR=ROOT/'outputs/round51'
MODEL=ROOT/'.cache/round51/wan'
sys.path.insert(1,str(ROOT/'validation/round51'))


def bridge():
    DIR.mkdir(exist_ok=True)
    src=DIR/'guidance69.py'
    src.write_text('import cupy as cp\n'+f'combine=cp.RawKernel({GUIDE!r},"guidance")\n'+
                   'def place(model,ctx,z):\n    return model.to("cuda"),ctx.cuda(),z.cuda()\n')
    from metalport.compat import prepare
    assert not prepare(src)['review_count']
    sys.path.insert(0,str(DIR))


def cfg(module,cond,neg):
    cp=module.cp
    a,b=cond.float().contiguous(),neg.float().contiguous()
    out=cp.empty(a.shape,dtype=cp.float32)
    args=(cp.ndarray(a),cp.ndarray(b),np.float32(5),out,np.int32(5),np.int32(240),np.int32(48))
    times=[[],[]]
    for i in range(10):
        for j in (i%2,1-i%2):
            torch.mps.synchronize()
            t=perf_counter()
            if j:
                module.combine((8,3,24),(32,2,2),args)
                result=out._value
            else:
                result=b+5*(a-b)
            torch.mps.synchronize()
            times[j].append(1000*(perf_counter()-t))
            assert result.is_mps
            if i==0 and j==0:
                target=result.cpu()
            assert torch.equal(result.cpu(),target)
    return dict(fp32_identical=True,median_ms=[median(s[1:]) for s in times],samples_ms=times)


def run(mode,trajectory=False):
    assert diffusers.__version__=='0.35.2' and os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    cpu=mode=='cpu'
    assert cpu or not trajectory
    device='cpu' if cpu else 'mps'
    if cpu:
        torch.set_num_threads(6)
    sync=(lambda:None) if cpu else torch.mps.synchronize
    if mode in ('source','dynamic'):
        import metalport
        bridge()
        scope=metalport.enable('mps',root=DIR,placement=mode)
    else:
        scope=nullcontext()
    from fetch import verify,LOCK
    for name,entry in LOCK['files'].items():
        if name.startswith(('transformer/','scheduler/')):
            verify(MODEL/name,entry)
    f=PRIOR/'context.safetensors'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((PRIOR/'encode.json').read_bytes())['context_sha256']
    ctx=load_file(str(f))['context'].bfloat16()
    z=torch.randn((1,48,5,12,20),generator=torch.Generator().manual_seed(108))
    t=perf_counter()
    model=WanTransformer3DModel.from_pretrained(MODEL/'transformer',local_files_only=True,
        torch_dtype=torch.bfloat16,use_safetensors=True,low_cpu_mem_usage=True).eval()
    load=perf_counter()-t
    print(mode,'loaded',load,flush=True)
    hooks=[]
    with torch.inference_mode(),scope as active:
        t=perf_counter()
        if cpu:
            # One full-precision block at a time, beginning from the same BF16 weights.
            for name,child in model.named_children():
                if name!='blocks':
                    child.float()
            model.scale_shift_table.data=model.scale_shift_table.data.float()
            def up(block,args):
                block.float()
            def restore(block,args,result):
                block.bfloat16()
            for block in model.blocks:
                hooks.extend([block.register_forward_pre_hook(up),block.register_forward_hook(restore)])
        elif active:
            import guidance69
            model,ctx,z=guidance69.place(model,ctx,z)
        else:
            model,ctx,z=model.to('mps'),ctx.to('mps'),z.to('mps')
        assert all(v.device.type==device for v in model.parameters())
        sync()
        place=perf_counter()-t
        scheduler=UniPCMultistepScheduler.from_pretrained(MODEL/'scheduler',local_files_only=True,flow_shift=5.)
        scheduler.set_timesteps(20,device=device)
        step=scheduler.timesteps[0]
        ts=torch.ones(1,300,device=device)*step
        inputs=z.bfloat16()
        if cpu:
            inputs,ctx=inputs.float(),ctx.float()
        data={}
        captures={}
        taps=[]
        def capture(name):
            def hook(block,args,result):
                captures[name]=result.detach()
            return hook
        for i in (0,14,29):
            taps.append(model.blocks[i].register_forward_hook(capture(str(i))))
        elapsed=[]
        for i,branch in enumerate(('cond','uncond')):
            sync()
            start=perf_counter()
            with model.cache_context(branch):
                result=model(hidden_states=inputs,timestep=ts,encoder_hidden_states=ctx[i:i+1],
                             return_dict=False)[0]
            sync()
            elapsed.append(perf_counter()-start)
            assert result.device.type==device and result.shape==z.shape
            data[branch]=result
            for k,v in captures.items():
                assert v.device.type==device
                data[branch+k]=v
            print(mode,branch,elapsed[-1],flush=True)
        for h in taps:
            h.remove()
        data['guided']=data['uncond']+5*(data['cond']-data['uncond'])
        data['next']=scheduler.step(data['guided'],step,z,return_dict=False)[0]
        report=dict(mode=mode,device=device,fallback='0',load_s=load,place_s=place,
                    timestep=int(step),branch_s=elapsed,revision=LOCK['revision'])
        if active:
            report['guidance']=cfg(guidance69,data['cond'],data['uncond'])
            report['calls']=dict(active.counts)
        host={k:v.float().cpu().contiguous() for k,v in data.items()}
        assert all(torch.isfinite(v).all() for v in host.values())
        report['stats']=[float(v) for v in (data['next'].mean(),data['next'].std(),data['next'].abs().max())]
        if trajectory:
            import validation.round69.trajectory as full
            previous=load_file(str(OUT/'cpu.safetensors'))
            assert all(torch.equal(previous[k],v) for k,v in host.items())
            full.follow(model,scheduler,ctx,host['next'])
            return
        save_file(host,str(OUT/f'{mode}.safetensors'))
        (OUT/f'wan-{mode}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(report,flush=True)


if __name__=='__main__':
    run(sys.argv[1],sys.argv[2:]==['trajectory'])
