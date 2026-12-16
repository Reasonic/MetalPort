import json
import sys
import numpy as np
import torch
import metalport
from metalport.compiler import use_compiler
from metalport.runtime import Unsupported
from cuda122 import HERE,OUT


def main():
    sys.path.insert(0,str(HERE))
    source=(HERE.parents[1]/'round121/callers/dynamic.cu').read_text()
    with use_compiler(),metalport.enable('mps',root=HERE,native_streams=True,placement=sys.argv[1]) as active:
        import streams122 as api
        cp=api.cp
        a,b=[cp.cuda.Stream(non_blocking=True) for _ in range(2)]
        assert a.queue is not b.queue
        rng=np.random.default_rng(104)
        for n in (1,7,53,309):
            x=rng.integers(-63,64,(n,128)).astype('f')
            y=np.roll(x,-3,axis=1)-x
            ref=np.roll(y,-7,axis=1)-y
            for first,second in ((a,b),(b,a)):
                t=torch.from_numpy(x).to('mps')
                out=api.pipeline(source,t,first,second)
                np.testing.assert_array_equal(out,ref)
                assert torch.equal(t.cpu(),torch.from_numpy(x))
        assert active.counts['compiler/llvm_metal']==16
        assert active.counts['cupy/stream_explicit']==8 and active.counts['stream/native_wait']>=16
        results=dict(calls=dict(active.counts),exact=True,build=torch.__version__)
    try:
        a.synchronize()
    except Unsupported:
        results['stale_rejected']=True
    else:
        raise AssertionError('Stale queue')
    print(results,flush=True)
    (OUT/f'queues-{sys.argv[1]}.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()
