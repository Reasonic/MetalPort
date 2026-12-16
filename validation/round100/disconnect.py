"""Drop the sole loopback peer between the handshake and the first result."""
import json
import os
import sys
from pathlib import Path
from time import perf_counter,sleep

import torch
import torch.distributed as dist
from safetensors.torch import save_file
import metalport
from metalport.sharding import PipelineStage
from metalport.runtime import Unsupported
from validation.round95.probe import ROOT,start,open_group

OUT=ROOT/'outputs/round100'


def worker(rank,path,mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    open_group(rank,path,12)
    folder=Path(path).parent
    file=folder/'small.safetensors'
    if not rank:
        save_file(dict(left=torch.eye(12),right=torch.eye(12)),str(file))
    dist.barrier()
    device='cpu' if rank else 'mps'
    with metalport.enable(device,root=Path(__file__).parent,placement=mode):
        stage=PipelineStage(file,[['left'],['right']],device)
        x=None if rank else torch.ones((1,4,12),device=device)
        assert torch.equal(stage.run(lambda v:v+1,x),torch.full((1,4,12),3.,device=device))
        entered=folder/'entered'
        def call(v):
            entered.touch()
            return v+2
        if rank:
            # Disconnect inside the next transfer. No external process is touched.
            from metalport.sharding import _exchange
            import hashlib
            ticket=hashlib.sha256(stage.signature+(1).to_bytes(8,'little')).digest()
            _exchange(8,True,ticket,2)
            shape=torch.empty(3,dtype=torch.int64)
            dist.broadcast(shape,src=0)
            stop=perf_counter()+8
            while not entered.is_file():
                assert perf_counter()<stop
                sleep(.01)
            dist.destroy_process_group()
            return
        t=perf_counter()
        try:
            stage.run(call,x)
        except Unsupported as exc:
            assert isinstance(exc.__cause__,RuntimeError)
            elapsed=perf_counter()-t
            assert entered.is_file() and elapsed<15 and stage._failed
        else:
            raise AssertionError('disconnected peer returned a result')
        try:
            stage.run(call,x)
        except Unsupported:
            pass
        else:
            raise AssertionError('failed stage was reused')
        dist.destroy_process_group()
        info=dict(mode=mode,device=device,fallback='0',peer_disconnected=True,latency_s=elapsed,poisoned=True)
        print(info)
        (OUT/f'disconnect-{mode}.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    start(worker,sys.argv[1])
