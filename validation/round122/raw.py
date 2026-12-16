import json
import sys
import numpy as np
import metalport
from metalport.compiler import use_compiler
from cuda122 import HERE, OUT, rejected


def main():
    sys.path.insert(0,str(HERE))
    with use_compiler(),metalport.enable('mps',root=HERE) as active:
        import module122 as op
        names=['ops::iterate<float,3>','ops::iterate<half,5>']
        for dtype,steps,name in zip(('f','e'),(3,5),names):
            for n in (1,103,55001):
                x=np.linspace(-5,5,n,dtype=dtype)
                out=op.apply(x,name)
                ref=x.astype('f')
                for _ in range(steps):
                    ref=ref*.5+3
                np.testing.assert_array_equal(out,ref.astype(dtype))
        for bad in ('-I/tmp','-DVAL=4+5','--use_fast_math'):
            rejected(lambda:op.cp.RawModule(code=op.source,options=(bad,)),'options')
        rejected(lambda:op.cp.RawModule(code=op.source,name_expressions=('k();',)),'expression')
        assert active.counts['compiler/llvm_metal']==6
        print(active.counts)
        (OUT/'raw.json').write_text(json.dumps(dict(exact=6,negative=4,calls=active.counts),indent=2)+'\n')


if __name__=='__main__':
    main()
