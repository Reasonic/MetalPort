"""Compare two lowerings on identical upstream batched Triton LLVM."""
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import torch
from metalport.compiler import TritonKernel,tile
from cuda122 import OUT
from metalport.runtime import session
from metalport.metal_candidates import MetalChoices


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    gen=torch.Generator().manual_seed(223)
    rows=[]
    for payload in json.loads(Path(sys.argv[1]).read_bytes())[5:]:
        assert payload['name']=='batched_product'
        n=payload['constants']['M']
        k=TritonKernel(payload).kernel
        fast=replace(k,source=k.source.replace(tile.MMA,tile.MATRIX))
        assert fast.source!=k.source
        for count in (128,4096):
            a,b=torch.randn(2,count,n,n,dtype=torch.float16,generator=gen)
            ref=a.float()@b.float()
            x,y=a.to('mps'),b.to('mps')
            # Disable automatic selection only on the shuffle control.
            base=replace(k,source=k.source.replace('mp_mma(', 'mp_control('))
            variants=(base,fast)
            out=[torch.empty_like(ref,device='mps') for _ in variants]
            times=[[],[]]
            for j in range(13):
                for idx in ((0,1) if j%2==0 else (1,0)):
                    torch.mps.synchronize()
                    tick=perf_counter()
                    variants[idx].launch((count,),(32*k.warps,),(x,y,out[idx]),full=True)
                    torch.mps.synchronize()
                    if j:
                        times[idx].append((perf_counter()-tick)*1000)
            choices=MetalChoices()
            with session('mps',choices=choices) as counts:
                check=torch.empty_like(out[0])
                k.launch((count,),(32*k.warps,),(x,y,check),full=True)
                assert len(choices.reports)==1
                report=choices.reports[0]
                assert report['exact']
                k.launch((count,),(32*k.warps,),(x,y,check),full=True)
                assert len(choices.reports)==1
                assert counts['compiler/native_mma']==(2 if report['selected']=='matrix' else 0)
                assert torch.equal(check,out[0])
            a,b=[r.cpu() for r in out]
            errors=[float((r-ref).norm()/ref.norm()) for r in (a,b)]
            speed=median(times[0])/median(times[1])
            print(n,count,errors,torch.equal(a,b),[median(x) for x in times],speed,flush=True)
            assert max(errors)<1.e-6
            rows.append(dict(n=n,count=count,selection=report,ms=times,l2=errors,equal=torch.equal(a,b),speed=speed))
    (OUT/'bench.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
