"""A single three-result kernel through two independent CUDA APIs."""
import ast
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
from metalport.cuda_binding import resolve
from metalport.cuda_subset import lower
from metalport.runtime import Unsupported

HERE=Path(__file__).resolve().parent/'callers'
OUT=HERE.parents[2]/'outputs/round119'


def inputs():
    return {s.targets[0].id:s.value.value for s in ast.parse((HERE/'split119.py').read_text()).body
            if isinstance(s,ast.Assign)}


def rejected(fn):
    try:
        fn()
    except Unsupported:
        return
    raise AssertionError('incorrect launch accepted')


@torch.inference_mode()
def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    code=inputs()
    program=lower(code['KERNEL'],'moments')
    if mode=='before':
        assert not program
        rejected(lambda:resolve(code['CPP'],code['KERNEL']+code['WRAPPER'],['stats'],{}))
        return dict(rejected=2)
    assert len(program.extra_stores)==2 and program.grid_stride
    sync=torch.mps.synchronize
    rows=[]
    with metalport.enable('mps',root=HERE,placement=mode) as ctx:
        import split119
        fn=split119.build().stats
        raw=split119.module()
        raw.compile()
        cp=split119.cp
        for n in (1,1408,4099,1048581):
            x=(np.arange(n,dtype=np.int32)%31-9).astype(np.float32)/4
            y=(np.arange(n,dtype=np.int32)%17-5).astype(np.float32)/8
            gold=(x-y,x+y,x*y)
            a,b=[torch.from_numpy(v).to('mps') for v in (x,y)]
            buffers=[torch.full((n+8,),-123.,device='mps') for _ in gold]
            delta,total,prod=[t[3:-5] for t in buffers]
            args=tuple(map(cp.ndarray,(a,total,b,delta,prod)))+(np.int32(n),)
            stream=cp.cuda.get_current_stream()
            def cupy():
                raw((11,),(128,),args,stream=stream)
                return delta,total,prod
            for index in (0,1,2,4):
                invalid=list(args)
                invalid[3]=args[index]
                rejected(lambda:raw((11,),(128,),tuple(invalid)))
            assert all((v==-123).all() for v in buffers)
            calls=[lambda:fn(a,b),cupy,lambda:(a-b,a+b,a*b)]
            times=[[],[],[]]
            for trial in range(10):
                for j in range(3):
                    idx=(j+trial)%3
                    sync()
                    t=perf_counter()
                    values=calls[idx]()
                    sync()
                    times[idx].append(1000*(perf_counter()-t))
                    assert len(values)==3
                    for observed,ref in zip(values,gold):
                        assert observed.is_mps
                        np.testing.assert_array_equal(observed.cpu().numpy(),ref)
            assert all((v[:3]==-123).all() and (v[-5:]==-123).all() for v in buffers)
            rows.append(dict(n=n,times=times,median=[median(t[1:]) for t in times],exact=True,rejections=4))
        print(mode,rows[-1]['median'],dict(ctx.counts))
        return dict(mode=mode,device='mps',fallback='0',rows=rows,calls=dict(ctx.counts))


if __name__=='__main__':
    sys.path.insert(0,str(HERE))
    mode=sys.argv[1]
    (OUT/f'multi-{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
