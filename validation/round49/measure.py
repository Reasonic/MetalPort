"""Unchanged Liger squared ReLU operator with its three required helper definitions."""
import ast
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
import tarfile
from time import perf_counter

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'.cache/round49'
ARCHIVE=ROOT/'.cache/round48/liger.tar.gz'
DEST=BASE/'sample'
OUT=ROOT/'outputs/round49'
REV='b7d2917956cfdd0a5a047c472506cecc9f61b86b'


def extract():
    digest=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    assert digest=='1ca8e7ec00674308a005f887c6cf79e56511bc61e741d9e150860682af19bb3b'
    package=DEST/'liger_kernel/ops'
    package.mkdir(parents=True,exist_ok=True)
    for folder in (package,package.parent):
        (folder/'__init__.py').touch()
    with tarfile.open(ARCHIVE) as files:
        def read(name):
            return files.extractfile(f'Liger-Kernel-{REV}/src/liger_kernel/ops/{name}.py').read()
        raw=read('relu_squared')
        utils=read('utils').decode()
    (package/'relu_squared.py').write_bytes(raw)
    lines=utils.splitlines(keepends=True)
    helpers=[n for n in ast.parse(utils).body if isinstance(n,ast.FunctionDef)
             and n.name in ('ensure_contiguous','is_hip','calculate_settings')]
    assert len(helpers)==3
    imports='import functools\nimport torch\nimport triton\nimport triton.language as tl\n'
    (package/'utils.py').write_text(imports+'\n'.join(''.join(lines[n.lineno-1:n.end_lineno]) for n in helpers))
    return dict(archive=digest,revision=REV,module=hashlib.sha256(raw).hexdigest())


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    unfused=mode.startswith('torch-')
    mode=mode.removeprefix('torch-')
    source=extract()
    sys.path.insert(0,str(DEST))
    if mode in ('mpsify','TorchDevice'):
        sys.path.insert(1,str(ROOT/'validation/round41'))
        from segment import competitor
        competitor(mode)
        try:
            import liger_kernel.ops.relu_squared
        except ModuleNotFoundError as exc:
            assert exc.name=='triton'
            return dict(missing=exc.name)
        raise AssertionError()
    import torch
    import metalport
    old=mode=='before'
    runtime=BASE/'unfused' if unfused else BASE/'before' if old else ROOT
    assert Path(metalport.__file__).resolve().parent==runtime/'metalport'
    from metalport.compat import prepare
    count=prepare(DEST)['review_count']
    if old:
        assert count>0
        return dict(review=count,source=source)
    assert not count
    gen=torch.Generator().manual_seed(143)
    sync=torch.mps.synchronize
    rows=[]
    with metalport.enable('mps',root=DEST,placement=mode) as active:
        from liger_kernel.ops import relu_squared as op
        assert Path(op.__file__).resolve()==DEST/'liger_kernel/ops/relu_squared.py'
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            for shape in [(1,1),(7,31),(3,11,128),(41,257),(64,4097),(128,8192)]:
                a,b=torch.randn((2,*shape),generator=gen).to(dtype)
                x,dy=a.to('mps'),b.to('mps')
                for name in ('forward','backward'):
                    fwd=name=='forward'
                    ref=(a.double().relu().square() if fwd else b.double()*2*a.double().relu()).to(dtype)
                    def original():
                        return op.relu_squared_forward(x) if fwd else op.relu_squared_backward(x,dy)
                    def native():
                        pos=x.relu()
                        return pos*pos if fwd else dy*2*pos
                    first=[]
                    ms=[[],[]]
                    for i in range(9):
                        for j in (i%2,1-i%2):
                            sync()
                            t=perf_counter()
                            y=original() if j else native()
                            sync()
                            (ms[j] if i else first).append(1000*(perf_counter()-t))
                            assert y.is_mps and y.dtype==dtype and y.shape==shape
                            if i in (0,8):
                                torch.testing.assert_close(y.cpu(),ref,rtol=0,atol=0)
                    rows.append(dict(dtype=str(dtype),shape=shape,op=name,exact=True,first_ms=first,
                                     ms=ms,median_ms=list(map(median,ms))))
        return dict(source=source,mode=mode,device='mps',fallback='0',torch=torch.__version__,
                    rows=rows,calls=dict(active.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    data=run(mode)
    print(mode,data.get('calls',data))
    (OUT/(mode+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
