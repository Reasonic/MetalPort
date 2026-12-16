"""Run one CuPy source on MPS or on an actual CUDA device, verifying full buffers."""
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent/'callers'
sys.path.insert(0,str(HERE))


def run(mode):
    assert mode in ('source','dynamic','cuda')
    cuda=mode=='cuda'
    if cuda:
        assert torch.cuda.is_available(), 'requires a CUDA PyTorch build and GPU'
        context=nullcontext()
    else:
        import metalport
        assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
        context=metalport.enable('mps',root=HERE,placement=mode)
    with torch.inference_mode(),context as ctx:
        import grid118
        cp=grid118.cp
        kernel=grid118.raw()
        if cuda:
            assert cp.__name__=='cupy' and cp.cuda.runtime.getDeviceCount()>0
        else:
            assert cp.__name__=='metalport.cupy_ops'
        stream=cp.cuda.get_current_stream()
        kernel.compile()
        rows=[]
        for n,g,b in ((13,3,128),(384,3,128),(4099,1,32),(65541,1,1),(1048579,32,256)):
            a=(np.arange(n,dtype=np.int32)%31-15).astype(np.float32)/8
            y=(np.arange(n,dtype=np.int32)%17-8).astype(np.float32)/4
            gold=np.ones(n+4,dtype=np.float32)
            gold[2:-2]=(a-y)**2+.5*a
            out=cp.ones(n+4,dtype=cp.float32)
            args=cp.asarray(a),cp.asarray(y),out[2:-2],np.int32(n)
            times=[]
            for _ in range(6):
                stream.synchronize()
                t=perf_counter()
                kernel((g,),(b,),args,stream=stream)
                stream.synchronize()
                times.append(1000*(perf_counter()-t))
                actual=cp.asnumpy(out)
                assert actual.tobytes()==gold.tobytes()
            rows.append(dict(n=n,g=g,b=b,inputs=sha256(a.tobytes()+y.tobytes()).hexdigest(),
                             output=sha256(actual.tobytes()).hexdigest(),times=times,median=median(times[1:])))
        data=dict(mode=mode,device='cuda' if cuda else 'mps',source=sha256(grid118.KERNEL.encode()).hexdigest(),
                  rows=rows,calls={} if cuda else dict(ctx.counts))
        if cuda:
            data.update(gpu=torch.cuda.get_device_name(),cupy=cp.__version__,driver=cp.cuda.runtime.driverGetVersion())
            ref=json.loads((ROOT/'evidence/round118/results.json').read_bytes())['results']['raw-source']
            assert ref['source']==data['source'] and len(rows)==len(ref['rows'])
            for row,expected in zip(rows,ref['rows']):
                assert all(row[k]==expected[k] for k in ('n','g','b','inputs','output'))
        else:
            data['fallback']='0'
        print(mode,len(rows),data['calls'])
        return data


if __name__=='__main__':
    mode=sys.argv[1]
    path=ROOT/'outputs/round118'/('external-cuda.json' if mode=='cuda' else f'raw-{mode}.json')
    path.write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
