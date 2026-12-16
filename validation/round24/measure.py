"""Compare checked row programs with synchronized native MPS and CPU FP64."""
import importlib
import json
import os
from statistics import median
import sys
from time import perf_counter

import torch
import metalport
from baseline import DIR, ROOT

CASES = [('single',63,127,128), ('dense',9,4097,256), ('multi',11,513,64),
         ('causal',257,263,128), ('multi',2,1048589,1024), ('dense',1,151936,512)]


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    gen = torch.Generator().manual_seed(108)
    sys.path.insert(0,str(DIR))
    rows = []
    with metalport.enable('mps',root=DIR,placement=mode) as active:
        for name,h,w,block in CASES:
            fn = importlib.import_module(name).normalize
            for dtype in (torch.float32,torch.float16,torch.bfloat16):
                data = torch.randn(h,w+4,generator=gen).to(dtype)
                data[0,2] = 10000
                if h>2:
                    data[1,2:-2] = -10000
                    data[2,-3] = 10000
                count = torch.arange(1,h+1,dtype=torch.int32) if name=='causal' else (
                    torch.linspace(0,w,h).int() if name=='multi' else torch.full((h,),w,dtype=torch.int32))
                if name=='multi' and h==2:
                    count[1]=w-1
                    data[1,2:-2]=0
                    data[1,-4]=10
                invalid = torch.arange(w)[None,:]>=count[:,None]
                ref = data[:,2:-2].double().masked_fill(invalid,-torch.inf).softmax(-1).masked_fill(invalid,0)
                rounded = ref.to(dtype).double()
                x = data.to('mps')[:,2:-2]
                length = count.to('mps')
                guard = x.new_full((h,w+6),-77)
                y = guard[:,3:-3]
                args = [x,y]+([length] if name=='multi' else [])+[w+4,w+6,w,block]

                def native():
                    v = x.float()
                    if name in ('causal','multi'):
                        cutoff = (torch.arange(1,h+1,device='mps',dtype=torch.int32)
                                  if name=='causal' else length)
                        hidden = torch.arange(w,device='mps',dtype=torch.int32)[None,:]>=cutoff[:,None]
                        z = v.masked_fill(hidden,-torch.inf).softmax(-1).masked_fill_(hidden,0)
                    else:
                        z = v.softmax(-1)
                    y.copy_(z)

                first,ms,errors = [],[[],[]],[]
                for iteration in range(7):
                    for route in (iteration%2,1-iteration%2):
                        y.fill_(float('nan'))
                        torch.mps.synchronize()
                        tick = perf_counter()
                        if route:
                            fn[(h,)](*args)
                        else:
                            native()
                        torch.mps.synchronize()
                        elapsed = (perf_counter()-tick)*1000
                        if iteration:
                            ms[route].append(elapsed)
                        else:
                            first.append(elapsed)
                        if iteration==6:
                            assert x.device.type==y.device.type=='mps'
                            z = y.cpu().double()
                            assert z.isfinite().all() and (z[invalid]==0).all()
                            assert (guard[:,[0,1,2,-3,-2,-1]]==-77).all()
                            tol = {torch.float32:2e-5,torch.float16:.001,torch.bfloat16:.008}[dtype]
                            torch.testing.assert_close(z,ref,atol=2e-6 if dtype!=torch.bfloat16 else 1e-5,rtol=tol)
                            mass = (z.sum(-1)-(count>0).double()).abs().max().item()
                            # Measure representation loss separately from computation.
                            cast_mass = (rounded.sum(-1)-(count>0).double()).abs().max().item()
                            added = (z.sum(-1)-rounded.sum(-1)).abs().max().item()
                            assert added < tol and (mass < tol or torch.equal(z,rounded)), (added,mass,cast_mass)
                            errors.append(dict(max_abs=(z-ref).abs().max().item(),mass=mass,
                                               rounded_reference_mass_error=cast_mass,extra_mass_error=added))
                            if not route:
                                baseline=z
                row = dict(kernel=name,shape=[h,w],block=block,dtype=str(dtype),first_ms=first,ms=ms,
                           median_ms=list(map(median,ms)),errors=errors,max_abs_vs_mps=(baseline-z).abs().max().item())
                print(name,w,dtype,row['median_ms'],row['max_abs_vs_mps'],flush=True)
                rows.append(row)
        assert sum(active.counts.values())==7*len(rows)
        return dict(device='mps',torch=torch.__version__,fallback='0',calls=dict(active.counts),rows=rows)


if __name__=='__main__':
    mode = sys.argv[1]
    (ROOT/f'outputs/round24/{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
