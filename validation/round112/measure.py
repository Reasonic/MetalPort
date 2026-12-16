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
OUT=ROOT/'outputs/round112'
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
        scratch=HERE.parent/mode
        scratch.mkdir(exist_ok=True,parents=True)
        os.environ['TORCH_EXTENSIONS_DIR']=str(scratch)
        os.chdir(scratch)
        try:
            import model_new_ex_add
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
    expected=HERE.parent/'before' if mode=='before' else ROOT
    assert Path(metalport.__file__).resolve().parent==expected/'metalport'
    sync=torch.mps.synchronize
    with metalport.enable('mps',root=HERE,placement='source' if mode=='before' else mode) as ctx:
        sync()
        t=perf_counter()
        try:
            import model_new_ex_add as example
        except Unsupported as exc:
            assert mode=='before'
            return dict(mode=mode,reason=str(exc),sha256=DIGEST)
        sync()
        setup=perf_counter()-t
        assert mode!='before'
        assert Path(example.__file__).resolve()==HERE/'model_new_ex_add.py'
        fn=example.ModelNew().eval()
        try:
            import model_new_ex_fuse_gelu
        except Unsupported:
            pass
        else:
            raise AssertionError('unexpected acceptance of a multi-export wrapper')
        rows=[]
        for h,w in [(1,1),(13,17),(16,32),(129,513),(1025,1023)]:
            cpu=torch.linspace(-4.125,3.875,h*w+1,dtype=torch.float32,device='cpu')
            x=cpu.to('mps')[1:].view(h,w)
            rhs=cpu[:-1].roll(7).view(h,w).clone()
            z=rhs.to('mps')
            expected=cpu[1:].view(h,w)+rhs
            native_error=0.
            trials=[[],[]]
            for step in range(10):
                for j in range(2):
                    i=(step+j)%2
                    op=(torch.add,fn)[i]
                    sync()
                    t=perf_counter()
                    y=op(x,z)
                    sync()
                    trials[i].append(1000*(perf_counter()-t))
                    assert y.is_mps and y.dtype==torch.float32
                    if i:
                        assert torch.equal(y.cpu(),expected)
                    else:
                        torch.testing.assert_close(y.cpu(),expected,atol=0,rtol=1e-6)
                        native_error=max(native_error,float((y.cpu()-expected).abs().max()))
            assert torch.equal(x.cpu().flatten(),cpu[1:]) and torch.equal(z.cpu(),rhs)
            rows.append(dict(shape=[h,w],exact=True,native_max_abs=native_error,first=[v.pop(0) for v in trials],
                             warm=trials,median=list(map(median,trials))))
        invalid=[x.half(),x.cpu(),x.t(),x.flatten(),x[None],x[:0]]
        for value in invalid:
            try:
                fn(x,value)
            except Unsupported:
                continue
            raise AssertionError('invalid layout or dtype')
        return dict(mode=mode,device='mps',sha256=DIGEST,setup_s=setup,rows=rows,
                    unsupported_gelu=OTHER,rejected=len(invalid),fallback='0',calls=dict(ctx.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    result=run(mode)
    print(mode,result.get('reason',result.get('missing',result.get('calls'))))
    (OUT/f'{mode}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
