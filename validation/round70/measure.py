"""Before/after checks and paired MPS timing for pitched rows."""
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import numpy as np
import torch
import metalport
from metalport.compat import prepare
from metalport.cuda_subset import lower
from fixtures import SOURCES

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round70'
BASE=ROOT/'.cache/round70'
DIR=BASE/'src'


def run(mode):
    old=mode=='before'
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    assert Path(metalport.__file__).resolve().parent==(BASE/'before' if old else ROOT)/'metalport'
    DIR.mkdir(exist_ok=True)
    sys.path.insert(0,str(DIR))
    src=DIR/'pitch70.py'
    sources=SOURCES
    src.write_text('import cupy as cp\n'+''.join(
        f'{name}=cp.RawKernel({text!r},{name!r})\n' for name,text in sources.items()))
    review=prepare(src)['review_count']
    if old:
        assert review and all(lower(s,n) is None for n,s in sources.items())
        return dict(review=review,rejected=list(sources))
    assert not review
    if mode in ('mpsify','TorchDevice'):
        from validation.round41.segment import competitor
        competitor(mode)
        try:
            import pitch70
        except ModuleNotFoundError as exc:
            assert exc.name=='cupy'
            return dict(stage='import',missing=exc.name)
        raise AssertionError('Need to benchmark the matched forward')
    return benchmark(mode)


def benchmark(mode):
    from safetensors.torch import load_file
    import hashlib
    path=OUT/'context.safetensors'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((OUT/'encode.json').read_bytes())['new_sha']
    ctx=load_file(str(path))['context']
    sync=torch.mps.synchronize
    with metalport.enable('mps',root=DIR,placement=mode) as active:
        t=perf_counter()
        import pitch70
        cp=pitch70.cp
        setup=perf_counter()-t
        rows=[]
        for name in SOURCES:
            fn=getattr(pitch70,name)
            for h,w,pad in [(1,1,1),(3,17,0),(33,63,1),(129,1027,17),(513,2049,31)]:
                a,b=w+pad,w+2*pad
                output_width=h if name=='swap2' else w
                stride=output_width+(3*pad if name!='pack' else 0)
                output_rows=w if name=='swap2' else h
                x=((np.arange(h*a).reshape(h,a)%29-14)*.125).astype(np.float32)
                y=((np.arange(h*b).reshape(h,b)%31-15)*.25).astype(np.float32)
                bias=np.arange(w,dtype=np.float32)
                x[:,w:]=np.nan
                y[:,w:]=np.nan
                u,v,s=[torch.from_numpy(k).to('mps') for k in (x,y,bias)]
                src,other,vec=map(cp.ndarray,(u,v,s))
                r,c,xs,ys,os=map(np.int32,(h,w,a,b,stride))
                for offset in (0,5):
                    gold=np.full(offset+output_rows*stride+3,-16384.,np.float32)
                    output=cp.asarray(gold.copy())
                    dst=output[offset:-3]
                    control=torch.full((output_rows,stride),-16384.,device='mps')
                    target=control[:,:output_width]
                    expected=gold[offset:-3].reshape(output_rows,stride)[:,:output_width]
                    if name=='blend':
                        args=(src,other,dst,np.float32(.5),r,c,xs,ys,os)
                        expected[:]=x[:,:w]+.5*y[:,:w]
                        def native():
                            return torch.add(u[:,:w],v[:,:w],alpha=.5,out=target)
                    elif name=='swap2':
                        args=(dst,src,vec,os,r,c,xs)
                        expected[:]=(x[:,:w]+bias).T
                        def native():
                            return torch.add(u[:,:w].T,s[:,None],out=target)
                    else:
                        args=(src,dst,c,xs,r)
                        expected[:]=x[:,:w]
                        def native():
                            return target.copy_(u[:,:w])
                    grid=((w+31)//32,(h+3)//4)
                    def translated():
                        fn(grid,(32,4),args)
                        return dst._value
                    stamps=[[],[]]
                    for i in range(10):
                        target.fill_(torch.nan)
                        dst._value.view(output_rows,stride)[:,:output_width].fill_(torch.nan)
                        for j in (i%2,1-i%2):
                            sync()
                            start=perf_counter()
                            result=(native if not j else translated)()
                            sync()
                            stamps[j].append(1000*(perf_counter()-start))
                            assert result.is_mps and result.dtype==torch.float32
                        if i in (0,9):
                            np.testing.assert_array_equal(output.get(),gold)
                            np.testing.assert_array_equal(control.cpu().numpy(),gold[offset:-3].reshape(control.shape))
                    rows.append(dict(name=name,shape=[h,w],padding=pad,offset=offset,exact=True,
                                     first_ms=[s[0] for s in stamps],warm_ms=[s[1:] for s in stamps],
                                     median_ms=[median(s[1:]) for s in stamps]))
        transfer=[]
        for hidden in ctx:
            # Extract the non-padding tokens per feature from a channel-major matrix.
            x=hidden.T.contiguous()
            h,p=x.shape
            w=int(hidden.ne(0).any(-1).sum())
            src=cp.ndarray(x.to('mps'))
            dst=cp.empty((h,w),dtype=cp.float32)
            pitch70.pack(((w+31)//32,(h+3)//4),(32,4),(src,dst,*map(np.int32,(w,p,h))))
            assert dst._value.is_mps and torch.equal(dst._value.cpu().T,hidden[:w])
            transfer.append(dict(width=w,pitch=p,rows=h,exact=True))
        print(mode,len(rows),dict(active.counts),flush=True)
        return dict(mode=mode,device='mps',fallback='0',setup_s=setup,rows=rows,
                    transfer=transfer,calls=dict(active.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
