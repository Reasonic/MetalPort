"""Probe two packed Liger gated kernels and the device function they call."""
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
BASE=ROOT/'.cache/round64'
OUT=ROOT/'outputs/round64'
DEST=BASE/'example'


def extract():
    info=json.loads((ROOT/'evidence/round49/results.json').read_text())['before']['source']
    path=ROOT/'.cache/round48/liger.tar.gz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==info['archive']
    with tarfile.open(path) as f:
        src=f.extractfile('Liger-Kernel-'+info['revision']+'/src/liger_kernel/ops/swiglu.py').read().decode()
    names=['silu']+['_swiglu_fused_gate_up_'+name+'_kernel' for name in ('forward','backward')]
    lines=src.splitlines(keepends=True)
    code=['import triton\nimport triton.language as tl\n']
    for fn in ast.parse(src).body:
        if isinstance(fn,ast.FunctionDef) and fn.name in names:
            code.append(''.join(lines[fn.decorator_list[0].lineno-1:fn.end_lineno]))
    assert len(code)==4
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
    src_info=src
    gen=torch.Generator().manual_seed(121)
    rows=[]
    sync=torch.mps.synchronize
    with metalport.enable('mps',root=DEST,placement=mode) as active:
        import gated
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            for n,w in ((1,1),(5,127),(17,1025),(257,4096)):
                src=torch.randn(n,2*w,generator=gen).to(dtype)
                gradient=torch.randn(n,w,generator=gen).to(dtype)
                gate,up=src.double().chunk(2,dim=1)
                sig=gate.sigmoid()
                dc=gradient.double()
                val=gate*sig
                forward=(val*up).to(dtype)
                backward=torch.cat((dc*(val*(1-sig)+sig)*up,dc*val),dim=1).to(dtype)
                original=src.to('mps')
                grad=gradient.to('mps')
                block=1<<(w-1).bit_length()
                for op in ('forward','backward','inplace'):
                    bwd=op!='forward'
                    fn=getattr(gated,'_swiglu_fused_gate_up_'+('backward' if bwd else 'forward')+'_kernel')[(n,)]
                    y=original.clone()
                    out=y if op=='inplace' else torch.empty_like(y if bwd else grad)
                    args=(grad,y,out) if bwd else (y,out)
                    oracle=backward if bwd else forward
                    ms=[[],[]]
                    cold=[]
                    err=[0.,0.]
                    diff=0.
                    for i in range(9):
                        for j in (i%2,1-i%2):
                            y.copy_(original)
                            if op!='inplace':
                                out.fill_(float('nan'))
                            sync()
                            start=perf_counter()
                            if j:
                                fn(*args,2*w,w,ffn_size=w,BLOCK_SIZE=block,num_warps=4)
                            else:
                                a,b=y.chunk(2,dim=1)
                                a=a.float()
                                if bwd:
                                    s=a.sigmoid()
                                    h=a*s
                                    out.copy_(torch.cat((grad*(h*(1-s)+s)*b,grad*h),dim=1))
                                else:
                                    out.copy_(torch.nn.functional.silu(a)*b.float())
                            sync()
                            (ms[j] if i else cold).append(1000*(perf_counter()-start))
                            if i in (0,8):
                                assert out.is_mps and out.dtype==dtype
                                if op!='inplace':
                                    assert torch.equal(y,original)
                                result=out.cpu().double()
                                if not j:
                                    control=result
                                else:
                                    diff=max(diff,float((result-control).norm()/control.norm().clamp_min(1e-9)))
                                rel=float((result-oracle.double()).norm()/oracle.double().norm().clamp_min(1e-9))
                                assert rel<(.00001 if dtype==torch.float32 else .002),(op,n,w,dtype,rel)
                                err[j]=max(err[j],rel)
                    assert diff<.002
                    rows.append(dict(op=op,dtype=str(dtype),shape=[n,w],block=block,native_delta=diff,
                                     relative_l2=err,ms=ms,first_ms=cold,median_ms=list(map(median,ms))))
        return dict(device='mps',mode=mode,fallback='0',source=src_info,rows=rows,calls=dict(active.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    if mode.startswith('staged-'):
        from unittest.mock import patch
        with patch('metalport.row_fusion.packed_shader',return_value=None):
            report=run(mode.removeprefix('staged-'))
    else:
        report=run(mode)
    print(mode,report.get('calls',report))
    (OUT/(mode+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
