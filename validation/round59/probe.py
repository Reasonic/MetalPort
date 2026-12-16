"""Two local processes, using a file rendezvous and loopback only."""
from pathlib import Path
import os
import tempfile
from datetime import timedelta
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT=Path(__file__).resolve().parents[2]


def open_group(rank,path,seconds=30):
    assert os.environ['GLOO_SOCKET_IFNAME']=='lo0'
    dist.init_process_group('gloo',init_method=Path(path).as_uri(),rank=rank,world_size=2,
                            timeout=timedelta(seconds=seconds))


def probe(rank,path):
    open_group(rank,path)
    try:
        t=torch.tensor([float(rank+1)])
        dist.all_reduce(t)
        assert t.item()==3
        print('local Gloo',rank,t.item(),flush=True)
    finally:
        dist.destroy_process_group()


def start(worker,*args):
    with tempfile.TemporaryDirectory(dir=ROOT/'.cache/round59') as tmp:
        mp.spawn(worker,args=(str(Path(tmp)/'store'),*args),nprocs=2,join=True)


if __name__=='__main__':
    start(probe)
