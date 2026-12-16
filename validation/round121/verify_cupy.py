import json
import sys
import numpy as np
import metalport
from metalport.compiler import use_compiler
from kernels import HERE, OUT, kernels, rejected


def main():
    sys.path.insert(0,str(HERE))
    src=dict(kernels())
    code=src['lookup']+'\n'+src['prefix']
    rng=np.random.default_rng(121)
    rows=[]
    for mode in ('source','dynamic'):
        with use_compiler(),metalport.enable('mps',root=HERE,placement=mode) as active:
            import cupy121
            for n in (64,320,32768):
                x=rng.normal(size=n).astype('f')
                ids=rng.permutation(n).astype('i')
                y,z=cupy121.invoke(code,x,ids)
                gold=x[ids].reshape(-1,64).cumsum(1).ravel()
                np.testing.assert_array_equal(y,x[ids])
                np.testing.assert_allclose(z,gold,rtol=1.e-5,atol=1.e-5)
                rows.append(dict(n=n,mode=mode,max_abs=float(abs(z-gold).max())))
            assert active.counts['compiler/llvm_metal']==6,active.counts
            print(active.counts)
            rejected(lambda:cupy121.cp.RawKernel(code,'lookup',options=('-O3',)),'options')
            rejected(lambda:cupy121.cp.RawModule(code=code).get_function('missing'),'LLVM')
    (OUT/'cupy.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':
    main()
