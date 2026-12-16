"""Matched quantized projection timings on the same weights and inputs."""
import json
import sys
from statistics import median
from time import perf_counter
import os
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
import metalport
from metalport.quantized import load_linear
from reference import ROOT,B
from pack import checkpoint,NANO
from run import HERE,OUT


def indexed(m,x):
    a=x.reshape(-1,x.size(-1))
    mask=a.abs()>=m.threshold
    clean=a.masked_fill(mask,0.)
    scale=clean.abs().amax(1,keepdim=True)
    q=(clean*(127./scale.masked_fill(scale==0,1.))).round().clamp(-127,127)
    cols=mask.any(0)
    q=q.masked_fill(cols[None],0.)
    total=None
    for j in range(0,q.size(1),1024):
        z=F.linear(q[:,j:j+1024],m.weight[:,j:j+1024].float())
        total=z if total is None else total+z
    y=total*(scale*m.SCB[None,:])*(1./(127.*127.))
    ids=torch.where(cols)[0]
    if ids.numel():
        w=m.weight.index_select(1,ids).float()*(m.SCB[:,None]/127.)
        y=y+F.linear(a.index_select(1,ids),w)
    return y.reshape(*x.shape[:-1],m.weight.size(0))


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    sys.path.insert(0,str(NANO))
    saved=checkpoint()
    from model import GPT,GPTConfig
    with metalport.enable('mps',root=HERE,placement=mode):
        import backend
        from unittest.mock import patch
        net=GPT(GPTConfig(**saved['model_args']))
        net.load_state_dict(saved['model'],strict=True)
        net=backend.place(net.eval())
        bank=load_file(B/'int8.safetensors')
        layers=[]
        for k in bank:
            if k.endswith('.weight'):
                m=load_linear(bank,k[:-7],device='mps',threshold=3.)
                layers.append(m)
                net.set_submodule(k[:-7],m)
        assert len(layers)==24
        tokens=torch.tensor([[0,14,5,1,28,3,8,9,7,12]],device='mps')
        ms=[[],[]]
        errors=[]
        for r in range(11):
            pair=[]
            for j in (r%2,1-r%2):
                cls=type(layers[0])
                with patch.object(cls,'forward',cls.forward if j else indexed):
                    torch.mps.synchronize()
                    start=perf_counter()
                    y=net(tokens)[0]
                    torch.mps.synchronize()
                    elapsed=(perf_counter()-start)*1000
                    if r:
                        ms[j].append(elapsed)
                    pair.append(y.cpu())
            torch.testing.assert_close(*pair,atol=2e-5,rtol=1e-5)
            errors.append(float((pair[0]-pair[1]).abs().max()))
        return dict(ms=ms,median_ms=list(map(median,ms)),max_abs=max(errors))


if __name__=='__main__':
    mode=sys.argv[1]
    report=run(mode)
    print(mode,report['median_ms'],report['max_abs'])
    (OUT/('bench-'+mode+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
