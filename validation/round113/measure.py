"""Import the upstream CUDA loader from its unmodified, pinned checkout."""
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter


ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'.cache/round112/upstream'
OUT=ROOT/'outputs/round113'
DIGEST='f734ea5631257ff53e85da892c8a1549cde75ec6f896f4922d458da269ddd9ca'
assert sha256((HERE/'model_new_ex_add.py').read_bytes()).hexdigest()==DIGEST
OTHER='7bbd5d3117a5b8574ccd9483aeb59eebee9aec7062b4d58aa55b12890c968922'
assert sha256((HERE/'model_new_ex_fuse_gelu.py').read_bytes()).hexdigest()==OTHER
sys.path.insert(0,str(HERE))


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    if mode in ('mpsify','TorchDevice'):
        sys.path.append(str(ROOT))
        from validation.round41.segment import competitor
        competitor(mode)
        scratch=ROOT/'.cache/round113'/mode
        scratch.mkdir(exist_ok=True,parents=True)
        os.environ['TORCH_EXTENSIONS_DIR']=str(scratch)
        os.chdir(scratch)
        try:
            import model_new_ex_fuse_gelu
        except (OSError,RuntimeError) as exc:
            msg=str(exc)
            for key in ('CUDA_HOME','Ninja is required','CUDA was not found','nvcc'):
                if key in msg:
                    return dict(mode=mode,missing=key,error=type(exc).__name__)
            raise
        raise AssertionError('Competitor loaded the extension, measure it')
    import torch
    import metalport
    from metalport.runtime import Unsupported
    expected=ROOT/'.cache/round113/before' if mode=='before' else ROOT
    assert Path(metalport.__file__).resolve().parent==expected/'metalport'
    sync=torch.mps.synchronize
    with metalport.enable('mps',root=HERE,placement='source' if mode=='before' else mode) as ctx:
        sync()
        t=perf_counter()
        try:
            import model_new_ex_fuse_gelu as example
        except Unsupported as exc:
            assert mode=='before'
            return dict(mode=mode,reason=str(exc),sha256=OTHER)
        sync()
        setup=perf_counter()-t
        assert mode!='before'
        assert Path(example.__file__).resolve()==HERE/'model_new_ex_fuse_gelu.py'
        fn=example.ModelNew().eval()
        write=example.fused_gelu.my_gelu_out
        rows=[]
        for n in (1,255,256,257,3073,602112,1048575):
            cpu=torch.linspace(-6.25,7.25,n+2,dtype=torch.float32,device='cpu')[1:-1]
            x=cpu.to('mps').repeat(2)[1:n+1]
            expected=cpu.roll(-1)
            gold=torch.nn.functional.gelu(expected.double(),approximate='tanh')
            full=torch.full((n+8,),-17.,device='mps')
            out=full[3:-5]
            trials=[[],[],[]]
            errors=[0.,0.,0.]
            for step in range(10):
                for j in range(3):
                    i=(step+j)%3
                    if i==2:
                        out.fill_(float('nan'))
                    sync()
                    t=perf_counter()
                    if i==0:
                        y=torch.nn.functional.gelu(x,approximate='tanh')
                    elif i==1:
                        y=fn(x)
                    else:
                        y=write(out,x)
                        assert y is out
                    sync()
                    trials[i].append(1000*(perf_counter()-t))
                    assert y.is_mps and y.dtype==torch.float32
                    value=y.cpu()
                    torch.testing.assert_close(value.double(),gold,atol=2e-6,rtol=2e-6)
                    errors[i]=max(errors[i],float((value.double()-gold).abs().max()))
                    if i==1:
                        allocated=value
                assert torch.equal(allocated,out.cpu())
            assert torch.equal(x.cpu(),expected)
            assert (full[:3]==-17.).all() and (full[-5:]==-17.).all()
            rows.append(dict(n=n,exact_pair=True,max_abs=errors,first=[v.pop(0) for v in trials],
                             warm=trials,median=list(map(median,trials))))
        saved=full.clone()
        invalid=[(out,x.half()),(out,x.cpu()),(out,x[::2]),(out[:0],x[:0]),(x,x),
                 (out,x[None]),(out.half(),x),(None,x)]
        for dst,src in invalid:
            try:
                write(dst,src)
            except Unsupported:
                assert torch.equal(saved,full) and torch.equal(x.cpu(),expected)
                continue
            raise AssertionError('unsafe call')
        return dict(mode=mode,device='mps',sha256=OTHER,setup_s=setup,rows=rows,
                    rejected=len(invalid),fallback='0',calls=dict(ctx.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    result=run(mode)
    print(mode,result.get('reason',result.get('missing',result.get('calls'))))
    (OUT/f'{mode}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
