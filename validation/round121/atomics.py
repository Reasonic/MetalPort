"""Runtime shared capacity, contended global atomics and rollback across four outputs."""
import json
import numpy as np
import metalport
from metalport.compiler import use_compiler
from kernels import HERE,OUT,rejected


def main():
    from metalport import cupy_ops as cp
    with use_compiler(),metalport.enable('mps') as active:
        hist=cp.RawKernel((HERE/'histogram.cu').read_text(),'aggregate')
        dynamic=cp.RawKernel((HERE/'dynamic.cu').read_text(),'neighbors')
        rng=np.random.default_rng(898)
        rows=[]
        for width in (32,93,256):
            n=width*51
            x=rng.integers(-2,6,n,dtype=np.int32).astype('f')*.25
            ids=rng.integers(0,13,n,dtype=np.int32)
            indices=np.arange(n,dtype=np.int32)
            gold=[np.ones(13,dtype='i'),np.zeros(13,dtype='f'),
                  np.full(13,n,dtype='i'),np.full(13,-1,dtype='i')]
            output=[cp.asarray(t) for t in gold]
            for v,fn,src in zip(gold,[np.add,np.add,np.minimum,np.maximum],[1,x,indices,indices]):
                fn.at(v,ids,src)
            xx=cp.asarray(x)
            def run():
                hist((51,),(width,),(cp.asarray(ids),xx,*output,np.int32(n)))
            run()
            for actual,ref in zip(output,gold):
                np.testing.assert_array_equal(cp.asnumpy(actual),ref)
            ids[-1]=13
            rejected(run,'bounds')
            for actual,ref in zip(output,gold):
                np.testing.assert_array_equal(cp.asnumpy(actual),ref)
            out=cp.empty_like(xx)
            def launch(size):
                dynamic((51,),(width,),(xx,out,np.int32(7)),shared_mem=size)
            launch(width*4)
            ref=(np.roll(x.reshape(51,width),-7,axis=1).flatten()-x)
            np.testing.assert_array_equal(cp.asnumpy(out),ref)
            for size,msg in ((0,'size'),(4*width-4,'bounds'),(4*width+1,'size'),(32768,'size')):
                rejected(lambda:launch(size),msg)
                np.testing.assert_array_equal(cp.asnumpy(out),ref)
            rows.append(dict(width=width,n=n,exact=True,rejections=5))
        assert active.counts['compiler/llvm_metal']==6
        print(rows)
        (OUT/'atomics.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':
    main()
