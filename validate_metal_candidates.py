"""Hardware-only checks. Explicitly run on an idle Apple silicon GPU."""
import argparse
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import torch
import metalport
from metalport.metal_candidates import _correlation, _separable
from metalport.motion import adaptive_separable, cost_volume
from metalport.attention import flash_attn_func


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh report path")
    gen = torch.Generator(device="cpu").manual_seed(108)
    def draw(*shape):
        return torch.randn(*shape,generator=gen)
    def check(y,ref):
        assert y.device.type == "mps"
        actual = y.cpu()
        torch.testing.assert_close(actual,ref,rtol=1e-5,atol=2e-5)
        return float((actual-ref).abs().max())

    def measure(op, kernel, routed, inputs, ref):
        torch.mps.synchronize()
        start = perf_counter()
        direct = kernel(*inputs)
        torch.mps.synchronize()
        first_ms = 1000*(perf_counter()-start)
        error = check(direct,ref)
        start = perf_counter()
        result = routed(*inputs)
        torch.mps.synchronize()
        calibration_ms = 1000*(perf_counter()-start)
        row = dict(op=op, shape=list(inputs[0].shape), direct_max_abs=error,
                   selected_max_abs=check(result,ref), first_direct_ms=first_ms,
                   calibration_including_first_result_ms=calibration_ms, cached_ms=[])
        for _ in range(6):
            start = perf_counter()
            result = routed(*inputs)
            torch.mps.synchronize()
            row["cached_ms"].append(1000*(perf_counter()-start))
        check(result,ref)
        report["checks"].append(row)

    report = dict(torch=torch.__version__,macos=platform.mac_ver()[0],python=sys.version.split()[0],checks=[])
    with metalport.enable("mps",tune_metal=True) as run:
        # Test direct kernels separately so a rejected implementation cannot
        # appear to pass via the reference path. Use nonzero storage offsets.
        for c,h,w,r,s,d in [(7,11,17,3,2,2),(32,7,8,10,1,2),(196,7,16,4,1,1),
                            (96,28,64,4,1,1),(32,112,256,4,1,1)]:
            a,b = draw(2,1,c,h,w+1)[...,1:].unbind(0)
            ref = torch.nn.functional.unfold(b,2*r+1,dilation=d,padding=r*d,stride=s)
            centers = a[...,::s,::s]
            ref = (ref.view(1,c,(2*r+1)**2,-1)*centers.flatten(2)[:,:,None]).mean(1)
            ref = ref.view(1,-1,*centers.shape[2:])
            inputs = a.to("mps"),b.to("mps"),r,s,d
            measure("cost_volume",_correlation,cost_volume,inputs,ref)
        for kh,kw,h,w in [(3,5,8,17),(51,51,48,64)]:
            x = draw(1,3,h+kh-1,w+kw-1)
            v = draw(1,kh,h,w).softmax(1)
            u = draw(1,kw,h,w).softmax(1)
            patches = torch.nn.functional.unfold(x,(kh,kw)).view(1,3,kh,kw,h,w)
            ref = (patches * (v[:,:,None]*u[:,None])[:,None]).sum((2,3))
            inputs = tuple(t.to("mps") for t in (x,v,u))
            measure("adaptive_separable",_separable,adaptive_separable,inputs,ref)
        q,k,v = draw(3,1,256,4,64).half().unbind(0)
        expected = torch.nn.functional.scaled_dot_product_attention(
            *(t.float().transpose(1,2) for t in (q,k,v)),is_causal=True).transpose(1,2)
        y = flash_attn_func(*(t.to("mps") for t in (q,k,v)),causal=True)
        assert y.device.type == "mps"
        torch.testing.assert_close(y.cpu().float(),expected,rtol=0.003,atol=0.002)
        report["attention_max_abs"] = float((y.cpu().float()-expected).abs().max())
        torch.mps.synchronize()
        report.update(calls=dict(run.counts),trials=run.choices.reports)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x") as file:
        json.dump(report,file,indent=2,allow_nan=False)
    print(report["calls"])


if __name__ == "__main__":
    main()
