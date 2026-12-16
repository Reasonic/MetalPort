"""Dedicated local workers for cross-rank validation and peer loss."""
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import metalport
from metalport.collectives import staged_gloo
from validation.round119.disconnect import rejected

ROOT=Path(__file__).resolve().parents[2]


def worker(rank,folder,mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0' and os.environ['GLOO_SOCKET_IFNAME']=='lo0'
    dist.init_process_group('gloo',init_method=(Path(folder)/'store').as_uri(),
                            rank=rank,world_size=3,timeout=timedelta(seconds=8))
    original=dist.all_reduce,dist.all_gather
    try:
        with metalport.enable('mps',root=Path(__file__).parent/'callers',placement=mode),staged_gloo(),torch.no_grad():
            x=torch.full((3,4),rank+.25,device='mps')
            outputs=[torch.full_like(x,-1) for _ in range(3)]
            invalid=[lambda:dist.all_reduce(x.t() if rank else x),
                     lambda:dist.all_reduce(x.half() if rank==1 else x),
                     lambda:dist.all_reduce(x[:2] if rank==1 else x),
                     lambda:dist.all_reduce(x,async_op=bool(rank)),
                     lambda:dist.all_gather(outputs if rank else [x,*outputs[1:]],x),
                     lambda:dist.all_gather(outputs,x) if rank else dist.all_reduce(x)]
            for call in invalid:
                rejected(call)
                assert all((t==-1).all() for t in outputs) and (x==rank+.25).all()
            dist.all_gather(outputs,x)
            assert all((t==i+.25).all() for i,t in enumerate(outputs))
            dist.all_reduce(x)
            assert (x==3.75).all()
            dist.barrier()
            if rank==1:
                return
            start=perf_counter()
            failed=rejected(lambda:dist.all_reduce(x))
            elapsed=perf_counter()-start
            assert failed.__cause__ is not None and elapsed<12
            assert 'Rebuild' in str(rejected(lambda:dist.all_reduce(x)))
            assert (x==3.75).all()
        assert original==(dist.all_reduce,dist.all_gather)
        data=dict(mode=mode,rank=rank,device='mps',fallback='0',rejected=len(invalid),recovered=True,
                  latency=elapsed,no_reuse=True,restored=True,untouched=True)
        print(data,flush=True)
        (ROOT/f'outputs/round120/drop-{mode}-{rank}.json').write_text(json.dumps(data,indent=2)+'\n')
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=ROOT/'.cache/round120') as tmp:
        mp.spawn(worker,args=(tmp,sys.argv[1]),nprocs=3,join=True)
