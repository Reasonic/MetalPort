"""CUDA math transfer probe with two real latent buffers."""
import hashlib,json,os,sys
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import numpy as np
import metalport
from metalport.compat import prepare

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).parent/'callers'
OUT=ROOT/'outputs/round99'
sys.path.insert(0,str(HERE))


def buffers():
    for tag,f in (('wan','round82/384x640x17x20-5-5-source.npy'),('hunyuan','round89/224x384x17x20-89-source.npy')):
        file=OUT.parent/f
        assert hashlib.sha256(file.read_bytes()).hexdigest()==json.loads(file.with_suffix('.json').read_bytes())['sha256']
        yield tag,torch.from_numpy(np.load(file,allow_pickle=False).astype(np.float32)).flatten()
    for n in (1,127,128,129,4103,1048579):
        yield 'synthetic',torch.linspace(-9.,9.,n)


def direct(x,out):
    a=x.abs()
    b=(-a).exp()+(1.+a).log()
    c=x.cos()*x.sin()
    return torch.add(x.tanh()*(a+.125).sqrt()+b,c,out=out)


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    review=prepare(HERE/'unary99.py')['review_count']
    if mode=='before':
        assert review
        return dict(review=review)
    assert not review
    if mode in ('mpsify','TorchDevice'):
        from validation.round41.segment import competitor
        competitor(mode)
        try:
            import unary99
        except ModuleNotFoundError as e:
            assert e.name=='cupy'
            return dict(missing=e.name)
        raise AssertionError('matched run needed')
    rows=[]
    sync=torch.mps.synchronize
    with metalport.enable('mps',root=HERE,placement=mode) as ctx:
        t=perf_counter()
        import unary99
        unary99.op.compile()
        sync()
        setup=perf_counter()-t
        for tag,x in buffers():
            gold=direct(x.double(),torch.empty_like(x,dtype=torch.float64))
            src=x.to('mps')
            for offset in (0,5):
                storage=torch.full((x.numel()+2*offset,),19.,device='mps')
                out=storage[offset:offset+x.numel()]
                times=[[],[]]
                for i in range(6):
                    for j in (i%2,1-i%2):
                        out.fill_(float('nan'))
                        sync()
                        start=perf_counter()
                        (direct,unary99.run)[j](src,out)
                        sync()
                        times[j].append(1000*(perf_counter()-start))
                        assert out.is_mps
                        torch.testing.assert_close(out.cpu().double(),gold,rtol=2e-6,atol=3e-6)
                        if offset:
                            assert (storage[:offset]==19).all() and (storage[-offset:]==19).all()
                        if j:
                            error=float((out.cpu().double()-gold).abs().max())
                assert torch.equal(src.cpu(),x)
                rows.append(dict(tag=tag,n=x.numel(),offset=offset,first=[v.pop(0) for v in times],
                                 warm=times,median=list(map(median,times)),maximum=error))
        print(mode,dict(ctx.counts))
        return dict(mode=mode,device='mps',fallback='0',setup=setup,calls=dict(ctx.counts),rows=rows)


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'unary-{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
