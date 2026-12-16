"""Warp votes, compaction and shuffles with runtime participation masks."""
from pathlib import Path
import json
import torch
from metalport.compiler import cuda
from metalport.runtime import Unsupported

HERE=Path(__file__).parent/'callers'
OUT=HERE.parents[2]/'outputs/round123'


def reject(f):
    try:
        f()
    except Unsupported as e:
        return str(e)[:90]
    raise AssertionError('invalid input accepted')


def source(name):
    return (HERE/(name+'.cu')).read_text()


@torch.inference_mode()
def main():
    compact=cuda(source('compact'),'compact')
    votes=cuda(source('vote'),'votes')
    split=cuda(source('split'),'split')
    gen=torch.Generator().manual_seed(1331)
    rows=[]
    for width in (32,96,256,512):
        x=torch.randint(-7,9,(width*13//32,32),generator=gen,dtype=torch.int32)
        x[0].zero_()
        x[1].abs_().add_(1)
        x[2].zero_()
        x[2,31]=44
        m=x>0
        ranks=torch.where(m,m.int().cumsum(1)-1,-1)
        first=torch.where(m,x.gather(1,m.int().argmax(1,keepdim=True)),-1)
        xx=x.to('mps')
        a,b=torch.empty_like(xx),torch.empty_like(xx)
        n=torch.empty_like(xx[:,0]).contiguous()
        compact.launch((13,),(width,),(xx,a,b,n),full=True)
        assert torch.equal(a.cpu(),ranks) and torch.equal(b.cpu(),first) and torch.equal(n.cpu(),m.sum(1))
        workspace=torch.zeros_like(n)
        votes.launch((13,),(width,),(xx,n,workspace))
        ref=(m.long()*(1<<torch.arange(32))).sum(1).int()
        assert torch.equal(workspace.cpu(),ref)
        hi=torch.where(m,torch.arange(32),-1).amax(1)
        assert torch.equal(n.cpu(),hi+m.any(1)*128+m.all(1)*1024)
        y=torch.empty_like(xx[:width//32])
        split.launch((1,),(width,),(xx,y),full=True)
        k=torch.arange(32)
        src=torch.where(k<16,k^7,torch.where(k>=19,k-3,k))
        assert torch.equal(y.cpu(),x[:width//32,src])
        rows.append(dict(width=width,warps=x.size(0),exact=True))
    prior=y.clone()
    errors=[]
    for bad in ('0xffffffffu','0x00007fffu'):
        op=cuda(source('split').replace('0x0000ffffu',bad),'split')
        errors.append(reject(lambda:op.launch((1,),(width,),(xx,y),full=True)))
        assert 'shuffle' in errors[-1] and torch.equal(prior,y)
    print(rows,errors)
    (OUT/'warp.json').write_text(json.dumps(dict(rows=rows,errors=errors),indent=2)+'\n')


if __name__=='__main__':
    main()
