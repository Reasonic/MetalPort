"""Mismatched collective phases and departure of a real peer."""
import json
from time import perf_counter
import torch
import torch.distributed as dist
import metalport
from measure import HERE,OUT,WEIGHT,NAMES,rejected
from probe import start,open_group


def worker(rank,path):
    open_group(rank,path,seconds=6)
    try:
        with metalport.enable('mps' if rank==0 else 'cpu',root=HERE,placement='source'):
            import caller59
            shard=caller59.load(WEIGHT,NAMES)
            if rank:
                rejected(lambda:caller59.load(WEIGHT,NAMES))
            else:
                rejected(lambda:shard(torch.ones((1,896),device='mps')))
            dist.barrier()
            if rank:
                return
            t=perf_counter()
            try:
                shard(torch.ones((1,896),device='mps'))
            except RuntimeError as exc:
                elapsed=perf_counter()-t
                reason=next((k for k in ('closed','reset','eof','timed out') if k in str(exc).lower()),None)
                assert reason and elapsed<10
                row=dict(phase_mismatch_rejected=True,peer_departure_detected=True,seconds=elapsed,
                         timeout_s=6,signal=reason)
                (OUT/'failure.json').write_text(json.dumps(row,indent=2)+'\n')
                print(row)
            else:
                raise AssertionError("Missing rank should fail the collective")
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    start(worker)
