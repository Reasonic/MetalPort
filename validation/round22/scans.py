"""Test an independent program that centers each tile column and scans across rows."""
from pathlib import Path
from time import perf_counter
import os
import json
import sys
import torch
import metalport

SOURCE = """import triton
import triton.language as tl

@triton.jit
def center(src, dst, energy, n, B: tl.constexpr):
    p = tl.program_id(0)
    idx = p * B + tl.arange(0, B)
    ok = idx < n
    x = tl.load(src + idx, mask=ok, other=0).to(tl.float32)
    tile = tl.reshape(x, (8, 16))
    diff = tile - tl.sum(tile, 0) / 8.0
    scan = tl.cumsum(diff, axis=1)
    result = tl.reshape(scan, (128,))
    value = tl.sum(tl.sum(diff * diff, axis=0), axis=0)
    tl.store(dst + idx, result, mask=ok)
    tl.store(energy + p, value)
"""
ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT/'.cache/round22/scans'


def native(x):
    tile = torch.nn.functional.pad(x.float(), (0, -len(x)%128)).view(-1,8,16)
    diff = tile - tile.mean(1,keepdim=True)
    return diff.cumsum(-1).reshape(-1)[:len(x)].to(x.dtype), diff.square().sum((1,2)).to(x.dtype)


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    DIR.mkdir(exist_ok=True,parents=True)
    (DIR/'tile_probe.py').write_text(SOURCE)
    sys.path.insert(0,str(DIR))
    gen = torch.Generator().manual_seed(108)
    with metalport.enable('mps',root=DIR,placement=mode) as active:
        from tile_probe import center
        rows = []
        for n in (11,128,143,65537):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                ref = torch.randn(n,generator=gen,dtype=dtype)
                expected = native(ref)
                x = ref.to('mps')
                blocks = (n+127)//128
                guard = [x.new_full((k+2,),-33) for k in (n,blocks)]
                out = [y[1:-1] for y in guard]
                times = [[],[]]
                errors = []
                for i in range(7):
                    for use in (i%2,1-i%2):
                        torch.mps.synchronize()
                        start = perf_counter()
                        if use:
                            center[(blocks,)](x,*out,n,128)
                            result = out
                        else:
                            result = native(x)
                        torch.mps.synchronize()
                        ms = 1000*(perf_counter()-start)
                        if i:
                            times[use].append(ms)
                        if i==6:
                            for y,z in zip(result,expected):
                                assert y.device.type=='mps' and y.dtype==z.dtype
                                torch.testing.assert_close(y.cpu(),z,atol=2e-5,rtol=2e-5 if dtype==torch.float32 else .01)
                                errors.append((y.cpu().float()-z.float()).abs().max().item())
                assert all((y[[0,-1]]==-33).all() for y in guard)
                rows.append(dict(n=n,dtype=str(dtype),ms=times,max_abs=errors))
        assert active.counts['triton.reduce/multi_output']==84
        return dict(device='mps',fallback='0',calls=dict(active.counts),trials=rows)


if __name__=='__main__':
    mode = sys.argv[1]
    data = run(mode)
    (ROOT/'outputs/round22'/f'scans-{mode}.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(mode,data['calls'])
