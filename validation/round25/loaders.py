"""Fresh calls through real PyTorch load/load_inline imports on reviewed source pairs."""
from pathlib import Path
import json
import os
import sys

import torch
import metalport
from metalport.runtime import Unsupported
from run import ROOT,CACHE,OUT,verify

CALLER = """from torch.utils.cpp_extension import load_inline as inline
import torch.utils.cpp_extension as build

def strings(a, b, **kwargs):
    return inline("probe", cpp_sources=[a], cuda_sources=b, **kwargs)

def files(paths):
    return build.load("unrelated", sources=paths)
"""


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    verify()
    base = ROOT/'.cache/round25/caller'
    base.mkdir(exist_ok=True)
    (base/'consumer.py').write_text(CALLER)
    sys.path.insert(0,str(base))
    sg = next((ROOT/'.cache/round21').glob('stylegan2-pytorch-*/op'))
    sampler = CACHE/'raft/sampler'
    pairs = [(sampler/'sampler.cpp',sampler/'sampler_kernel.cu'),
             (sg/'fused_bias_act.cpp',sg/'fused_bias_act_kernel.cu'),
             (sg/'upfirdn2d.cpp',sg/'upfirdn2d_kernel.cu')]
    gen = torch.Generator().manual_seed(91)
    def sample(*dims):
        return torch.randn(dims,generator=gen,device='cpu').to('mps')
    errors=[]
    with metalport.enable('mps',root=base,placement=mode) as active:
        import consumer
        for i,(cpp,cu) in enumerate(pairs):
            a,b=[p.read_bytes().decode() for p in (cpp,cu)]
            for fn in (consumer.strings(a,b),consumer.files([cpp,cu])):
                if i==0:
                    volume = sample(1,3,4,5)
                    pos = sample(1,1,3,4).sigmoid()*4
                    y, = fn.forward(volume,pos,0)
                    lo = pos.floor().long().permute(0,2,3,1)
                    frac = (pos-pos.floor()).permute(0,2,3,1)
                    ref = torch.lerp(volume.gather(-1,lo),volume.gather(-1,lo+1),frac).permute(0,3,1,2)
                elif i==1:
                    x,bias = sample(2,7,9,13),sample(7)
                    y = fn.fused_bias_act(x,bias,x.new_empty(0),3,0,.2,1.4)
                    ref = torch.nn.functional.leaky_relu(x+bias[None,:,None,None],.2)*1.4
                else:
                    x=sample(2,9,11,3)
                    y=fn.upfirdn2d(x,x.new_ones((1,1)),1,1,1,1,0,0,0,0)
                    ref=x
                assert y.device.type=='mps' and y.isfinite().all()
                torch.testing.assert_close(y,ref,atol=2e-6,rtol=2e-6)
                errors.append((y-ref).abs().max().item())
            for src,options in [(b+'\n#error changed',{}),(b,{'extra_cflags':['-DALTERED']}),
                                (b,{'functions':'other'})]:
                try:
                    consumer.strings(a,src,**options)
                except Unsupported:
                    continue
                raise AssertionError("Changed semantics accepted")
        return dict(device='mps',fallback='0',calls=dict(active.counts),errors=errors,rejected=9)


if __name__=='__main__':
    mode=sys.argv[1]
    r=run(mode)
    print(r)
    (OUT/f'loaders-{mode}.json').write_text(json.dumps(r,indent=2)+'\n')
