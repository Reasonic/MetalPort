"""Diagnostic only. Compare small-model scores before native torch.topk."""
import sys
from unittest.mock import patch
import torch
import deep


def trace(mode):
    original=torch.topk
    probes=[]
    def capture(x,*args,**kwargs):
        result=original(x,*args,**kwargs)
        if x.shape[-1]==8:
            probes.append((x.cpu(),result.indices.cpu()))
        return result
    deep.OUT=deep.OUT/'trace'
    deep.OUT.mkdir(exist_ok=True)
    with patch.object(torch,'topk',capture):
        deep.run(mode)
    torch.save(probes,deep.OUT/(mode+'-scores.pt'))


if __name__=='__main__':
    trace(sys.argv[1])
