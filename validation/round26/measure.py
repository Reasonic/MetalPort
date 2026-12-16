"""Resident pointwise launch timings. No implicit PyTorch fallback."""
import json
import os
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from fixtures import DIR,ROOT,OUT,build


def run(mode):
    build()
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    sys.path.insert(0,str(DIR))
    if mode in ('TorchDevice','mpsify'):
        package=__import__(mode)
        assert Path(package.__file__).resolve().is_relative_to(ROOT/'.cache/compare'/mode)
        try:
            __import__('published')
        except ModuleNotFoundError as exc:
            assert exc.name=='cupy'
            return dict(error=str(exc),stage='import',fallback=os.environ['PYTORCH_ENABLE_MPS_FALLBACK'],shim_first=True)
        raise AssertionError('Review device placement before comparing')
    import torch
    import metalport
    from metalport.compat import prepare
    from metalport.runtime import Unsupported
    assert not prepare(DIR)['review_count']
    rows=[]
    gen=np.random.default_rng(108)
    with metalport.enable('mps',root=DIR,placement=mode) as active:
        import published, bounded
        cp=published.cp
        assert published.y.device.type=='mps'
        matrix=published.y.get()
        np.testing.assert_array_equal(matrix,2*np.arange(25,dtype=np.float32).reshape(5,5))
        for bad in ((4,),(6,)):
            try:
                published.add_kernel(bad,(5,),(published.x1,published.x2,published.y))
            except Unsupported:
                continue
            raise AssertionError('Invalid grid accepted')
        np.testing.assert_array_equal(matrix,published.y.get())
        sync=torch.mps.synchronize
        for bounded_case in (False,True):
            for n in ((1,127,129,65537,1048593) if bounded_case else (25,128,65536,1048576)):
                a,b=gen.standard_normal((2,n),dtype=np.float32)
                sync()
                t=perf_counter()
                x,y=cp.asarray(a),cp.asarray(b)
                sync()
                upload_ms=(perf_counter()-t)*1000
                assert x.device.type==y.device.type=='mps'
                guard=cp.ones(n+2,dtype=cp.float32)
                out=guard[1:-1]
                op=torch.mul if bounded_case else torch.add
                fn=bounded.product if bounded_case else published.add_kernel
                block=5 if n==25 else 128
                args=(x,y,out,np.int32(n)) if bounded_case else (x,y,out)
                grid=((n+block-1)//block,)
                ref=a*b if bounded_case else a+b
                native=(x._value,y._value,out._value)
                first,ms=[],[[],[]]
                for iteration in range(9):
                    for use in (iteration%2,1-iteration%2):
                        out._value.fill_(float('nan'))
                        sync()
                        t=perf_counter()
                        if use:
                            fn(grid,(block,),args)
                        else:
                            op(native[0],native[1],out=native[2])
                        sync()
                        elapsed=(perf_counter()-t)*1000
                        if iteration:
                            ms[use].append(elapsed)
                        else:
                            first.append(elapsed)
                        if iteration==8:
                            t=perf_counter()
                            result=guard.get()
                            download_ms=(perf_counter()-t)*1000
                            assert result[0]==result[-1]==1 and out.device.type=='mps'
                            np.testing.assert_array_equal(result[1:-1],ref)
                rows.append(dict(n=n,bounded=bounded_case,ms=ms,median_ms=list(map(median,ms)),first_ms=first,
                                 upload_ms=upload_ms,download_ms=download_ms,exact=True))
        assert active.counts['cupy.pointwise/torch']==82
        return dict(torch=torch.__version__,device='mps',calls=dict(active.counts),fallback='0',
                    published=matrix.tolist(),rows=rows)


if __name__=='__main__':
    mode=sys.argv[1]
    result=run(mode)
    print(mode,result.get('error',[tuple(round(x,4) for x in r['median_ms']) for r in result.get('rows',[])]))
    (OUT/f'{mode}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
