"""Probe four unchanged Liger gated kernels and the device function they call."""
import ast
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import tarfile

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'.cache/round50'
OUT=ROOT/'outputs/round50'
DEST=BASE/'example'


def extract():
    info=json.loads((ROOT/'evidence/round49/results.json').read_text())['before']['source']
    path=ROOT/'.cache/round48/liger.tar.gz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==info['archive']
    with tarfile.open(path) as f:
        src=f.extractfile('Liger-Kernel-'+info['revision']+'/src/liger_kernel/ops/swiglu.py').read().decode()
    names=['silu']+['_swiglu_'+name+'_kernel'+suffix for name in ('forward','backward') for suffix in ('','_tiled')]
    lines=src.splitlines(keepends=True)
    code=['import triton\nimport triton.language as tl\n']
    for fn in ast.parse(src).body:
        if isinstance(fn,ast.FunctionDef) and fn.name in names:
            code.append(''.join(lines[fn.decorator_list[0].lineno-1:fn.end_lineno]))
    assert len(code)==6
    DEST.mkdir(exist_ok=True)
    p=DEST/'gated.py'
    p.write_text('\n'.join(code))
    return dict(revision=info['revision'],operator=hashlib.sha256(src.encode()).hexdigest(),
                extracted=hashlib.sha256(p.read_bytes()).hexdigest())


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    src=extract()
    sys.path.insert(0,str(DEST))
    if mode in ('mpsify','TorchDevice'):
        sys.path.insert(1,str(ROOT/'validation/round41'))
        from segment import competitor
        competitor(mode)
        try:
            import gated
        except ModuleNotFoundError as exc:
            assert exc.name=='triton'
            return dict(missing=exc.name)
        raise AssertionError()
    import torch
    import metalport
    from metalport.compat import prepare
    old=mode=='before'
    assert Path(metalport.__file__).resolve().parent==(BASE/'before' if old else ROOT)/'metalport'
    count=prepare(DEST)['review_count']
    if old:
        assert count>0
        return dict(review=count,source=src)
    assert not count
    gen=torch.Generator().manual_seed(121)
    rows=[]
    sync=torch.mps.synchronize
    with metalport.enable('mps',root=DEST,placement=mode) as active:
        import gated
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            for n,w,scale in [(1,1,0.),(5,127,-.5),(17,1025,1.),(32,8193,1.25)]:
                data=torch.randn(3,n,w,generator=gen).to(dtype)
                u,v,grad=data.double()
                z=u*scale
                sig=z.sigmoid()
                val=z*sig
                reference=[(val.to(dtype)*data[1],),
                           ((grad*(val*(1-sig)+sig)*v*scale).to(dtype),(grad*val).to(dtype))]
                a,b,dc=data.to('mps').unbind()
                a,b=a.clone(),b.clone()
                first,second=a.clone(),b.clone()
                dest=torch.empty_like(a)
                for tiled in (False,True):
                    block=256 if tiled else 1<<(w-1).bit_length()
                    grid=(n,(w+block-1)//block) if tiled else (n,)
                    for backward in (False,True):
                        op='backward' if backward else 'forward'
                        fn=getattr(gated,'_swiglu_'+op+'_kernel'+('_tiled' if tiled else ''))[grid]
                        args=(dc,a,b) if backward else (a,b,dest)
                        def native():
                            x=a.float()*scale
                            s=x.sigmoid()
                            y=x*s
                            if backward:
                                da=dc*(y*(1-s)+s)*b*scale
                                db=dc*y
                                a.copy_(da)
                                b.copy_(db)
                            else:
                                torch.mul(y.to(dtype),b,out=dest)
                        ms=[[],[]]
                        cold=[]
                        err=[0.,0.]
                        pair=[]
                        for i in range(9):
                            for j in (i%2,1-i%2):
                                a.copy_(first)
                                b.copy_(second)
                                dest.fill_(float('nan'))
                                sync()
                                start=perf_counter()
                                if j:
                                    fn(*args,w,scale,w,BLOCK_SIZE=block,num_warps=4)
                                else:
                                    native()
                                sync()
                                (ms[j] if i else cold).append(1000*(perf_counter()-start))
                                if i in (0,8):
                                    outputs=(a,b) if backward else (dest,)
                                    assert all(x.is_mps and x.dtype==dtype for x in outputs)
                                    values=[x.cpu() for x in outputs]
                                    if j==0:
                                        pair=values
                                    for k,(value,oracle) in enumerate(zip(values,reference[backward])):
                                        torch.testing.assert_close(value,pair[k],rtol=0,atol=0)
                                        rel=float((value.double()-oracle.double()).norm()/oracle.double().norm().clamp_min(1e-9))
                                        assert rel<.002
                                        err[j]=max(err[j],rel)
                        rows.append(dict(op=op,dtype=str(dtype),shape=[n,w],scale=scale,grid=grid,block=block,
                                         exact_native=True,relative_l2=err,ms=ms,first_ms=cold,median_ms=list(map(median,ms))))
        return dict(device='mps',mode=mode,fallback='0',source=src,rows=rows,calls=dict(active.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    report=run(mode)
    print(mode,report.get('calls',report))
    (OUT/(mode+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
