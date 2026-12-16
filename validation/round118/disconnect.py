"""Exercise two owners and a third controller, including a dropped remote call."""
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file

import metalport
from metalport.expert_parallel import ExpertParallelGroup
from metalport.runtime import Unsupported

ROOT = Path(__file__).resolve().parents[2]


def rejected(call):
    try:
        call()
    except Unsupported as exc:
        return exc
    raise AssertionError('expected request to fail')


def worker(rank, folder, mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] == '0'
    assert os.environ['GLOO_SOCKET_IFNAME'] == 'lo0'
    folder = Path(folder)
    dist.init_process_group('gloo', init_method=(folder/'store').as_uri(),
                            rank=rank, world_size=3, timeout=timedelta(seconds=12))
    keys = ('g', 'u', 'd')
    local = folder / str(rank)
    save_file({k:torch.eye(12)*(1+rank) for k in keys}, local)
    hashes = [None]*3
    dist.all_gather_object(hashes, hashlib.sha256(local.read_bytes()).hexdigest())
    owners = {i:(i,sha) for i,sha in enumerate(hashes)}
    device = 'cpu' if rank else 'mps'
    with metalport.enable(device, root=Path(__file__).parent, placement=mode):
        def create(table):
            return ExpertParallelGroup(table, {rank:local}, keys, 12, device)
        rejected(lambda:create({**owners, 0:(0,'0'*64)} if rank==2 else owners))
        rejected(lambda:create({**owners, 2:(2,'0'*64)}))
        group = create(owners)
        assert [i for i,p in group._parts.items() if p.weights is not None] == [rank]
        x = None if rank else torch.ones((4,12),device=device)
        def invoke():
            return group.run(None if rank else lambda:[group(i,x) for i in (1,0,2)])
        def abort():
            raise RuntimeError('callback failed')
        if rank:
            rejected(group.run)
        else:
            try:
                group.run(abort)
            except RuntimeError as exc:
                assert str(exc)=='callback failed'
            else:
                raise AssertionError('lost callback error')
        assert not group._lost
        project = group._parts[2].project
        def fail(x):
            raise ValueError('injected failure')
        group._parts[2].project = fail
        rejected(invoke)
        group._parts[2].project = project
        actual = invoke()
        if not rank:
            for y, c in zip(actual, (2,1,3)):
                torch.testing.assert_close(y.cpu(), torch.nn.functional.silu(torch.full((4,12),float(c)))*c*c)
        dist.barrier()
        if rank==1:
            group._begin(None)
            assert group._command(None)==1
            dist.destroy_process_group()
            return
        start = perf_counter()
        exc = rejected(invoke)
        elapsed = perf_counter()-start
        assert isinstance(exc.__cause__, RuntimeError) and elapsed<15 and group._lost
        assert 'Rebuild' in str(rejected(invoke))
        dist.destroy_process_group()
        data = dict(rank=rank, mode=mode, device=device, fallback='0', owners=3,
                    remote_exception_recovered=True, disconnected=True, latency_s=elapsed, poisoned=True)
        print(data)
        (ROOT/f'outputs/round118/disconnect-{mode}-{rank}.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=ROOT/'.cache/round118') as tmp:
        mp.spawn(worker, args=(tmp, sys.argv[1]), nprocs=3, join=True)
