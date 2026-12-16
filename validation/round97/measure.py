"""One-dimensional, grid-stride and plane branches with two independent launch APIs."""
import hashlib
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


ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round97'
BASE=ROOT/'.cache/round97'
DIR=BASE/'src'
sys.path.append(str(ROOT))
from validation.round33.fixtures import CALLER
from fixtures import SOURCES,DECL,wrapper,units,caller
from validation.round92.fixtures import EXPORTS


def run(mode):
    old=mode=='before'
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    assert Path(metalport.__file__).resolve().parent==(BASE/'before' if old else ROOT)/'metalport'
    DIR.mkdir(exist_ok=True)
    sys.path.insert(0,str(DIR))
    src=DIR/'branch97.py'
    src.write_text(caller()+CALLER)
    review=prepare(src)['review_count']
    if old:
        rejected=[]
        for name,code in SOURCES.items():
            assert lower(code,name) is None
            try:
                resolve(DECL,wrapper(name),['blend'],{})
            except Unsupported:
                rejected.append(name)
        assert rejected==list(SOURCES)
        return dict(review=review,rejected=rejected)
    assert all(lower(code,name) for name,code in SOURCES.items())
    if mode in ('mpsify','TorchDevice'):
        from validation.round41.segment import competitor
        competitor(mode)
        try:
            import branch97
        except ModuleNotFoundError as exc:
            assert exc.name=='cupy'
            return dict(stage='import',missing=exc.name)
        raise AssertionError('Need to measure a matched execution')
    return benchmark(mode,review)


def inputs():
    paths=[('wan','round82/384x640x17x20-5-5-source.npy'),
           ('hunyuan','round89/224x384x17x20-89-source.npy')]
    for tag,path in paths:
        file=OUT.parent/path
        assert hashlib.sha256(file.read_bytes()).hexdigest()==json.loads(file.with_suffix('.json').read_bytes())['sha256']
        a=np.load(file,allow_pickle=False).astype(np.float32)
        yield tag,a.reshape(-1,a.shape[-1])
    for h,w in ((1,1),(7,17),(8,16),(9,17),(23,177),(1023,1025)):
        yield 'synthetic',((np.arange(h*w,dtype=np.float32)%31-15)*.125).reshape(h,w)


def benchmark(mode,review):
    sync=torch.mps.synchronize
    rows=[]
    with metalport.enable('mps',root=DIR,placement=mode) as ctx:
        start=perf_counter()
        import branch97 as mod
        funcs={key:mod.checked(DECL,wrapper(key),'blend').blend for key in SOURCES}
        paths=[DIR/'exports.cpp']+[DIR/(key+'.cu') for key in SOURCES]
        for file,contents in zip(paths,[EXPORTS]+units()):
            file.write_text(contents)
        multi=mod.files([str(p) for p in paths])
        setup=perf_counter()-start
        for tag,a in inputs():
            b=np.roll(a,4)
            h,w=a.shape
            n=a.size
            for offset in (0,3):
                def device(v):
                    return torch.from_numpy(np.pad(v.flatten(),(offset,2),constant_values=-77.)).to('mps')[offset:-2].view(h,w)
                x,y=device(a),device(b)
                buf=torch.full((offset+n+3,),-55.,device='mps')
                out=buf[offset:-3].view(h,w)
                ptrs=tuple(mod.cp.ndarray(v) for v in (x,y,out))
                for (key,fn),gain,limit in ((pair,g,l) for pair in funcs.items()
                                                 for g,l in ((.125,.25),(-.5,.75))):
                    linked=getattr(multi,'run_'+key)
                    args=(ptrs[0],np.float32(limit),ptrs[2],ptrs[1],np.float32(gain))
                    if key=='plane':
                        grid,block,sizes=((w+15)//16,(h+7)//8),(16,8),(np.int32(w),np.int32(h))
                    else:
                        grid,block,sizes=((1 if key=='shrink' else (n+127)//128),),(128,),(np.int32(n),)
                    if key=='residual':
                        packed=sizes+args
                    elif key=='shrink':
                        packed=args[:2]+sizes+args[2:]
                    else:
                        packed=args+sizes
                    raw=getattr(mod,key)
                    def formula(u,v,library):
                        if key=='residual':
                            d=u-v
                            return library.where(d>limit,v+limit,library.where(d<-limit,v-limit,u*gain))
                        if key=='shrink':
                            return library.where(u>=limit,u-limit,library.where(u<=-limit,u+limit,0.))*gain+v
                        t=library.minimum(u,v)
                        return library.where(t<limit,t*gain,t)
                    gold=formula(a,b,np)
                    samples=[[],[],[],[]]
                    for i in range(6):
                        for j in ((i+k)%4 for k in range(4)):
                            out.fill_(float('nan'))
                            sync()
                            t=perf_counter()
                            if j==0:
                                result=formula(x,y,torch)
                            elif j==1:
                                raw(grid,block,packed)
                                result=out
                            else:
                                result=(fn if j==2 else linked)(gain,y,limit,x)
                            sync()
                            samples[j].append(1000*(perf_counter()-t))
                            assert result.is_mps and result.dtype==torch.float32 and result.shape==x.shape
                            np.testing.assert_array_equal(result.cpu().numpy(),gold)
                    assert (buf[:offset]==-55.).all() and (buf[-3:]==-55.).all()
                    rows.append(dict(tag=tag,kernel=key,shape=[h,w],offset=offset,gain=gain,limit=limit,exact=True,
                                     median_ms=[median(s[1:]) for s in samples],
                                     warm_ms=[s[1:] for s in samples],first_ms=[s[0] for s in samples]))
                np.testing.assert_array_equal(x.cpu().numpy(),a)
                np.testing.assert_array_equal(y.cpu().numpy(),b)
        return dict(mode=mode,device='mps',fallback='0',setup_s=setup,rows=rows,calls=dict(ctx.counts),review=review)


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
