"""Check long vector padding, cropping and host-independent placement."""
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
import metalport

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round81'


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    if mode=='before':
        assert Path(metalport.__file__).resolve().parent==ROOT/'.cache/round81/before/metalport'
    path=ROOT/'outputs/round70/384x640x17x40-5-3.5-dynamic.npy'
    import numpy as np
    assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads(path.with_suffix('.json').read_bytes())['sha256']
    z=torch.from_numpy(np.load(path,allow_pickle=False)).reshape(-1)
    rows=[]
    sync=torch.mps.synchronize
    with metalport.enable('mps',root=Path(__file__).resolve().parent,
                          placement='source' if mode=='before' else mode) as ctx:
        import backend
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            for size in (len(z),1048591):
                x=(z if size==len(z) else torch.arange(size)%37).to(dtype)
                a=x.to('mps')
                for bounds in [(0,0),(0,49),(7,3),(-4,7),(9,-6)]:
                    ref=torch.constant_pad_nd(x,bounds,-2.)
                    for fn in (backend.functional,backend.constant):
                        times=[]
                        mismatches=0
                        for i in range(1 if mode=='before' else 6):
                            sync()
                            t=perf_counter()
                            y=fn(a,bounds,-2.)
                            sync()
                            times.append(1000*(perf_counter()-t))
                            assert y.is_mps and y.dtype==dtype and y.shape==ref.shape and y.data_ptr()!=a.data_ptr()
                            mismatches=int(torch.count_nonzero(y.cpu()!=ref))
                            if mode!='before':
                                assert mismatches==0,(dtype,size,bounds,fn.__name__,mismatches)
                        rows.append(dict(dtype=str(dtype),n=size,padding=bounds,api=fn.__name__,mismatches=mismatches,
                                         first_ms=times[0],warm_ms=times[1:],median_ms=median(times[1:]) if i else None))
        return dict(mode=mode,device='mps',fallback='0',rows=rows,calls=dict(ctx.counts))


if __name__=='__main__':
    name=sys.argv[1]
    result=run(name)
    print(name,len(result['rows']),sum(bool(r['mismatches']) for r in result['rows']),result['calls'])
    (OUT/(name+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
