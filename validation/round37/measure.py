"""Scatter contention and sparse convolution on the pinned FCGF point cloud."""
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import sys
import os
import numpy as np
import torch
import metalport
from metalport.sparse import neighborhood,sparse_conv3d

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/round37'
PIN='266f01df95375b33b4d259c40d9009f2f86dd7219ec23a9fb4fca92e3b3a1b02'


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    old=mode=='before'
    assert Path(metalport.__file__).resolve().parent==(ROOT/'.cache/round37/before' if old else ROOT)/'metalport'
    from metalport.compat import prepare
    review=prepare(HERE/'backend.py')['review_count']
    if old:
        assert review
        return dict(review=review)
    assert not review
    path=ROOT/'.cache/fcgf/src.npy'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==PIN
    points=np.load(path,allow_pickle=False)
    vox,inv=np.unique(np.floor(points/.09).astype(np.int64),axis=0,return_inverse=True)
    report=dict(mode=mode,device='mps',fallback='0',points=len(points),voxels=len(vox),pin=PIN)
    with metalport.enable('mps',root=HERE,placement=mode) as active:
        import backend
        gen=torch.Generator().manual_seed(108)
        sync=torch.mps.synchronize
        src=torch.from_numpy(points).float()
        x=backend.place(src)
        def measure(which,index,bins):
            ids=backend.place(index)
            ref=torch.zeros(bins,3,dtype=torch.float64).index_add_(0,index,src.double())
            if which=='mean':
                ref/=torch.bincount(index,minlength=bins).clamp_min(1)[:,None]
            fn=backend.scatter_mean if which=='mean' else backend.scatter_add
            rows=[]
            flags=(False,) if which=='mean' else (False,True)
            for flag in flags:
                torch.use_deterministic_algorithms(flag)
                times=[]
                errors=[]
                same=True
                for j in range(9):
                    sync()
                    start=perf_counter()
                    y=fn(x,ids,dim=0,dim_size=bins)
                    sync()
                    elapsed=(perf_counter()-start)*1000
                    assert y.is_mps and y.isfinite().all()
                    err=y.cpu().double()-ref
                    errors.append(float(err.abs().max()))
                    if j:
                        same=same and torch.equal(y,prior)
                        times.append(elapsed)
                    else:
                        prior=y
                if flag or which=='mean':
                    assert same
                relative=float(err.norm()/ref.norm())
                assert relative<1e-4
                rows.append(dict(deterministic_requested=flag,identical=same,ms=times,
                                 median_ms=median(times),max_abs=max(errors),relative_l2=relative))
            torch.use_deterministic_algorithms(False)
            report[which]=rows
            return y,ref
        measure('sum',torch.from_numpy(inv.reshape(-1)),len(vox))
        measure('contention',torch.zeros(len(src),dtype=torch.long),1)
        means,ref=measure('mean',torch.from_numpy(inv.reshape(-1)),len(vox))
        plan=neighborhood(vox,device='mps')
        w=torch.randn(27,3,8,generator=gen)*.125
        t=backend.place(w)
        y=sparse_conv3d(means,plan,t)
        lookup={tuple(p):j for j,p in enumerate(vox)}
        offsets=np.indices((3,3,3)).reshape(3,-1)[::-1].T-1
        target=torch.zeros(len(vox),8,dtype=torch.float64)
        for i,delta in enumerate(offsets):
            ids=torch.tensor([lookup.get(tuple(v),len(vox)) for v in vox+delta])
            target+=torch.cat((ref,ref.new_zeros(1,3)))[ids]@w[i].double()
        torch.testing.assert_close(y.cpu().double(),target,atol=1e-5,rtol=1e-5)
        report['sparse_max_abs']=float((y.cpu().double()-target).abs().max())
        report['calls']=dict(active.counts)
    return report


if __name__=='__main__':
    mode=sys.argv[1]
    r=run(mode)
    print(mode,r.get('calls'),r.get('sparse_max_abs'))
    (OUT/(mode+'.json')).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
