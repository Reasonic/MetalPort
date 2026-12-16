"""Two separate MPS processes and files on one physical Apple GPU."""
import json
import os
from pathlib import Path
import sys
import tempfile

import torch
import torch.distributed as dist
import metalport

from validation.round118.pipeline import ROOT, partition, evaluate, open_group, start


def worker(rank,path,mode,folder):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    torch.set_num_threads(2)
    open_group(rank,path,90)
    try:
        with metalport.enable('mps',root=Path(__file__).parent,placement=mode) as ctx:
            info=evaluate(folder,rank,mode,'mps',False)
            info.update(calls=dict(ctx.counts),physical_gpus=1)
            print(mode,rank,info['median_ms'],flush=True)
            target=ROOT/f'outputs/round119/pipeline-{mode}-{rank}.json'
            target.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=ROOT/'.cache/round119') as temp:
        local=Path(temp)/'stages'
        partition(local)
        start(worker,sys.argv[1],local)
