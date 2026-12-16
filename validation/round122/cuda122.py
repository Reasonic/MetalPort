"""Contended local histogram, shared memory phases and warp participation."""
import json
from pathlib import Path
import torch
from metalport.compiler import cuda
from metalport.runtime import Unsupported

HERE=Path(__file__).parent/'callers'
OUT=HERE.parents[2]/'outputs/round122'


def rejected(fn,reason):
    try:
        fn()
    except Unsupported as e:
        assert reason in str(e),e
        return
    raise AssertionError(reason)


@torch.inference_mode()
def main():
    hsrc=(HERE/'shared.cu').read_text()
    ssrc=(HERE/'shuffle.cu').read_text()
    hist=cuda(hsrc,'tally')
    warp=cuda(ssrc,'warp_sum')
    gen=torch.Generator().manual_seed(122)
    rows=[]
    for width in (32,64,128,512):
        n=23
        ids=torch.randint(16,(n,width),generator=gen,dtype=torch.int32)
        ids[0]=0
        x=torch.randint(-8,8,(n,width),generator=gen).float()*.125
        xx=x.to('mps')
        ii=ids.to('mps')
        counts=torch.full((n,16),-42,dtype=torch.int32,device='mps')
        sums=counts.float()
        hist.launch((n,),(width,),(ii,xx,counts,sums),full=True)
        for t,v in ((counts,torch.ones_like(ids)),(sums,x)):
            ref=torch.zeros(n,16,dtype=v.dtype).scatter_add_(1,ids.long(),v)
            assert torch.equal(t.cpu(),ref)
        y=torch.zeros(n*width//32,device='mps')
        warp.launch((n,),(width,),(xx,y),full=True)
        assert torch.equal(y.cpu(),x.reshape(-1,32).sum(1))
        rows.append(dict(width=width,blocks=n,exact=True))
    prior=counts.clone(),sums.clone()
    ii[-1,-1]=16
    rejected(lambda:hist.launch((n,),(width,),(ii,xx,counts,sums)),'bounds')
    ii.zero_()
    for src in (hsrc.replace('__syncthreads();','',1),hsrc.replace('counts[t]=0;','')):
        bad=cuda(src,'tally')
        rejected(lambda:bad.launch((n,),(width,),(ii,xx,counts,sums)),'hazard')
    assert torch.equal(prior[0],counts) and torch.equal(prior[1],sums)
    rejected(lambda:warp.launch((1,),(31,),(xx,y)),'shuffle')
    rejected(lambda:cuda(ssrc.replace('0xffffffff','0x7fffffffu'),'warp_sum'),'shuffle')
    elect=cuda((HERE/'cas.cu').read_text(),'elect')
    for _ in range(6):
        leader,votes,old=[torch.full((s,),-1,device='mps',dtype=torch.int32) for s in (1,13*128,13)]
        elect.launch((13,),(128,),(leader,votes,old))
        votes=votes.cpu().view(13,128)
        winners=(votes==-1)
        assert torch.all(winners.sum(1)==1)
        ids=torch.nonzero(winners.flatten()).flatten()
        assert torch.equal(votes[~winners],ids.repeat_interleave(127).int())
        old=old.cpu()
        assert (old==-1).sum()==1 and leader.item()==ids[old==-1].item()
        assert (old[old!=-1]==leader.item()).all()
    print(rows)
    (OUT/'cuda.json').write_text(json.dumps(dict(rows=rows,negative=5,cas_trials=6),indent=2)+'\n')


if __name__=='__main__':
    main()
