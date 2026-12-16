"""Two ranks split a pretrained gated MLP over CPU and MPS. No CUDA emulation of the transport."""
from pathlib import Path
import os
import sys
import json
from statistics import median
from time import perf_counter

import torch
import torch.distributed as dist
import torch.nn.functional as F
import metalport
from metalport.runtime import Unsupported
from probe import start,open_group,ROOT

HERE=Path(__file__).resolve().parent
OUT=ROOT/'outputs/round59'
WEIGHT=ROOT/'.cache/ports/qwen/model.safetensors'
NAMES=tuple('model.layers.0.mlp.'+part+'_proj.weight' for part in ('gate','up','down'))


def rejected(fn):
    try:
        fn()
    except Unsupported:
        return
    raise AssertionError("Invalid collective accepted")


def worker(rank,path,mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    torch.set_num_threads(2)
    open_group(rank,path)
    try:
        target='mps' if rank==0 else 'cpu'
        sync=torch.mps.synchronize if rank==0 else lambda:None
        with metalport.enable(target,root=HERE,placement=mode) as state:
            import caller59
            rejected(lambda: caller59.load(WEIGHT if not rank else WEIGHT.with_suffix('.absent'),NAMES))
            rejected(lambda: caller59.load(WEIGHT,NAMES if not rank else (NAMES[1],NAMES[0],NAMES[2])))
            sync()
            t=perf_counter()
            shard=caller59.load(WEIGHT,NAMES)
            sync()
            setup=perf_counter()-t
            assert shard.device.type==target and shard.interval==(rank*2432,(rank+1)*2432)
            assert all(w.device.type==target for w in shard.weights)
            rejected(lambda:shard(None))
            rejected(lambda:shard(torch.ones(1,896)))
            uid=torch.Generator().manual_seed(77)
            host=torch.randn(128,896,generator=uid)*.25
            x=caller59.place(host) if rank==0 else None
            original=shard.weights
            if rank:
                shard.weights=original[:2]
            rejected(lambda:shard(x))
            shard.weights=original
            results=[]
            for n in (1,17,128):
                samples=[]
                for i in range(7):
                    sync()
                    t=perf_counter()
                    out=shard(x[:n] if rank==0 else None)
                    sync()
                    samples.append(1000*(perf_counter()-t))
                    assert out.device.type==target and out.shape==(n,896)
                    if not i:
                        first=out.cpu()
                    else:
                        torch.testing.assert_close(out.cpu(),first,rtol=0,atol=0)
                results.append((n,first,samples))
            # Load the full projection only after all partitioned work has completed.
            from safetensors import safe_open
            with safe_open(str(WEIGHT),framework='pt') as src:
                g,u,d=[src.get_tensor(k).float().to(target) for k in NAMES]
            rows=[]
            for n,first,samples in results:
                val=host[:n].to(target)
                native=[]
                for i in range(7):
                    sync()
                    t=perf_counter()
                    ref=F.linear(F.silu(F.linear(val,g))*F.linear(val,u),d)
                    sync()
                    native.append(1000*(perf_counter()-t))
                err=float((first-ref.cpu()).norm()/ref.cpu().norm())
                assert err<1e-4,err
                rows.append(dict(n=n,relative_l2=err,first_ms=[native[0],samples[0]],
                                 warm_ms=[native[1:],samples[1:]],median_ms=[median(native[1:]),median(samples[1:])]))
            data=dict(mode=mode,device=target,rank=rank,interval=shard.interval,backend=dist.get_backend(),
                      load_s=setup,rows=rows,calls=dict(state.counts),fallback='0',rejections=5)
            print(mode,rank,[r['median_ms'] for r in rows],data['calls'],flush=True)
            (OUT/f'{mode}-{rank}.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    start(worker,sys.argv[1])
