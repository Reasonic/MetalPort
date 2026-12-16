"""Exercise FastVideo's original single-request backend inside FastWan."""
from contextlib import nullcontext
import json
import hashlib
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch
from diffusers import WanTransformer3DModel, AutoencoderKLWan
from safetensors.torch import load_file
from wan_video import decode_tensor
from metalport import enable

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BASE=ROOT/'.cache/round54'
OUT=ROOT/'outputs/round54'


def check(path, expected):
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==expected,path.name
    return expected


def extract():
    lock=json.loads((HERE/'lock.json').read_bytes())
    for name,digest in lock['files'].items():
        src=ROOT/'.cache/compare/official/fastvideo'/name
        check(src,digest)
        dst=BASE/'fastvideo'/name
        dst.parent.mkdir(exist_ok=True,parents=True)
        dst.write_bytes(src.read_bytes())
        check(dst,digest)
    sys.path.insert(0,str(BASE))


class UseBackend(torch.overrides.TorchFunctionMode):
    def __init__(self,impl):
        super().__init__()
        self.impl=impl

    def __torch_function__(self,func,types,args=(),kwargs=None):
        if func is torch.nn.functional.scaled_dot_product_attention:
            options=dict(kwargs or {})
            if not args:
                args=tuple(options.pop(k) for k in ('query','key','value'))
            assert len(args)==3 and options.keys()<=dict(attn_mask=0,dropout_p=0,is_causal=0,scale=0,enable_gqa=0).keys()
            assert options.get('attn_mask') is None and not any(options.get(k) for k in ('dropout_p','is_causal','enable_gqa'))
            assert options.get('scale') in (None,128**-.5)
            assert all(t.size(1)==12 and t.size(3)==128 and t.dtype==torch.float16 for t in args)
            q,k,v=[t.transpose(1,2) for t in args]
            return self.impl.forward(q,k,v,None).transpose(1,2)
        return func(*args,**(kwargs or {}))


@torch.inference_mode()
def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    extract()
    dit=ROOT/'.cache/ports/fastwan'
    vae=ROOT/'.cache/wan/vae'
    ctx=ROOT/'outputs/round51/context.safetensors'
    filename='diffusion_pytorch_model.safetensors'
    weights=dict(dit=check(dit/filename,'b01c847916349edb53f93338142b78077277140a8247332e354bcf6a00840b49'),
                 vae=check(vae/filename,'d6e524b3fffede1787a74e81b30976dce5400c4439ba64222168e607ed19e793'),
                 context=check(ctx,json.loads((ROOT/'outputs/round51/encode.json').read_bytes())['context_sha256']))
    sync=torch.mps.synchronize
    start=perf_counter()
    model,info=WanTransformer3DModel.from_pretrained(dit,torch_dtype=torch.float16,local_files_only=True,
                                                     use_safetensors=True,output_loading_info=True)
    assert not info['missing_keys'] and not info['mismatched_keys']
    assert set(info['unexpected_keys'])=={f'blocks.{i}.to_gate_compress.{p}' for i in range(30) for p in ('weight','bias')}
    model=model.eval().to('mps')
    decoder=AutoencoderKLWan.from_pretrained(vae,torch_dtype=torch.float32,local_files_only=True,
                                             use_safetensors=True).eval().to('mps')
    assert all(p.is_mps for net in (model,decoder) for p in net.parameters())
    prompt=load_file(str(ctx))['context'][:1].half().to('mps')
    gen=torch.Generator().manual_seed(108)
    noise=[torch.randn((1,16,3,24,40),generator=gen).to('mps') for _ in range(3)]
    steps=[(torch.tensor([s],device='mps'),s/1000,n/1000) for s,n in ((1000,757),(757,522),(522,0))]
    sync()
    setup=perf_counter()-start
    with enable('mps',root=BASE,placement=mode) as state:
        from fastvideo.attention.backends import flashinfer
        assert Path(flashinfer.__file__).resolve()==BASE/'fastvideo/attention/backends/flashinfer.py'
        impl=flashinfer.FlashInferImpl(12,128,False,128**-.5)
        assert impl.prefill_backend=='single'
        times=[[],[]]
        ref=None
        for trial in range(4):
            for which in (trial%2,1-trial%2):
                z=noise[0].clone()
                sync()
                start=perf_counter()
                with UseBackend(impl) if which else nullcontext():
                    for i,(ts,t,nxt) in enumerate(steps):
                        pred=model(hidden_states=z.half(),timestep=ts,encoder_hidden_states=prompt,return_dict=False)[0]
                        z=z-pred.float()*t
                        if nxt:
                            z=z*(1-nxt)+noise[i+1]*nxt
                frames=decode_tensor(decoder,z)
                sync()
                times[which].append(1000*(perf_counter()-start))
                assert z.is_mps and frames.is_mps and torch.isfinite(frames).all()
                assert frames.shape==(9,192,320,3) and frames.std()>.05
                pair=(z.cpu(),frames.cpu())
                if ref is None:
                    ref=pair
                for a,b in zip(pair,ref):
                    torch.testing.assert_close(a,b,atol=0,rtol=0)
                print(trial,which,times[which][-1],dict(state.counts),flush=True)
        assert state.counts['flashinfer/prefill']==4*3*30*2
        data=dict(mode=mode,weights=weights,device='mps',fallback='0',setup_s=setup,calls=dict(state.counts),
                  first_ms=[t[0] for t in times],warm_ms=[t[1:] for t in times],median_ms=[median(t[1:]) for t in times],
                  shape=list(frames.shape),exact=True,frames_sha256=hashlib.sha256(ref[1].numpy().tobytes()).hexdigest())
        np.save(OUT/(mode+'.npy'),ref[1].numpy())
        (OUT/(mode+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(sys.argv[1])
