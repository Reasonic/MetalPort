"""Import all four upstream Liger row kernels and execute both directions."""
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
import metalport
from metalport.compat import prepare

ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'.cache/round48/liger/src/liger_kernel/ops/softmax.py'
OUT=ROOT/'outputs/round119'
sys.path.insert(0,str(SRC.parent))


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    digest=hashlib.sha256(SRC.read_bytes()).hexdigest()
    assert digest=='a55d52499d2496a87665bcbaf2faa573b61138c68066164395a96653639a52a6'
    review=prepare(SRC)['review_count']
    if mode=='before':
        assert review
        return dict(review=review,sha256=digest)
    if mode in ('mpsify','TorchDevice'):
        from validation.round41.segment import competitor
        competitor(mode)
        try:
            import softmax
        except ModuleNotFoundError as exc:
            assert exc.name=='triton'
            return dict(missing=exc.name,sha256=digest)
        raise AssertionError('matched test needed')
    assert not review
    sync=torch.mps.synchronize
    rows=[]
    gen=torch.Generator().manual_seed(119)
    with metalport.enable('mps',root=SRC.parent,placement=mode) as ctx:
        import softmax
        assert Path(softmax.__file__).resolve()==SRC.resolve()
        for r,n in [(2,13),(17,257),(8,4099),(2,65536),(3,65539),(1,131083)]:
            x,dy=torch.randn((2,r,n),generator=gen,device='cpu')
            x[0,0]=28.
            y=x.double().softmax(-1)
            grad=y*(dy.double()-(dy.double()*y).sum(-1,keepdim=True))
            a,b=x.to('mps'),dy.to('mps')
            times=[[],[]]
            worst=[0.,0.]
            for step in range(6):
                for j in (step%2,1-step%2):
                    sync()
                    t=perf_counter()
                    if j==0:
                        prob,*spec=softmax._softmax_forward(a)
                        assert spec[-1]==(n>65536)
                        result=softmax._softmax_backward(b,prob,*spec)
                    else:
                        prob=a.softmax(-1)
                        result=prob*(b-(prob*b).sum(-1,keepdim=True))
                    sync()
                    times[j].append(1000*(perf_counter()-t))
                    assert prob.is_mps and result.is_mps
                    if j==0:
                        for idx,(got,ref) in enumerate(((prob,y),(result,grad))):
                            error=float((got.cpu().double()-ref).norm()/ref.norm())
                            assert error<.0001,(r,n,idx,error)
                            worst[idx]=max(worst[idx],error)
                        torch.testing.assert_close(result[0,0].cpu().double(),grad[0,0],rtol=.003,atol=1e-14)
            rows.append(dict(shape=[r,n],times=times,median=[median(t[1:]) for t in times],worst=worst))
            print(mode,n,rows[-1]['median'],worst,flush=True)
        return dict(mode=mode,device='mps',fallback='0',rows=rows,calls=dict(ctx.counts),sha256=digest)


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'rows-{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
