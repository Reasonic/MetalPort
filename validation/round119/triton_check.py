"""Exercise the original Triton compiler and interpreter without a GPU."""
import hashlib
import json
from pathlib import Path
import sys

WHEELS={'numpy':'ba10f8411898fc418a521833e014a77d3ca01c15b0c6cdcce6a0d2897e6dbbdf',
        'triton':'61413522a48add32302353fdbaaf92daaaab06f6b5e3229940d21b5207f47579'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def compile_kernel():
    from triton.compiler import compile, ASTSource
    from triton.backends.compiler import GPUTarget
    import kernels119
    results={}
    for name in sorted(key for key in vars(kernels119) if key.endswith('_kernel')):
        fn=getattr(kernels119,name)
        types=['*fp32','i32']*(3 if 'backward' in name else 2)+['i32','constexpr']
        sig=dict(zip(fn.arg_names,types))
        src=ASTSource(fn,signature=sig,constexprs={'BLOCK_SIZE':128})
        binary=compile(src,target=GPUTarget('cuda',89,32))
        assert ('.entry '+name+'(') in binary.asm['ptx']
        results[name]={k:digest(v if isinstance(v,bytes) else v.encode()) for k,v in binary.asm.items()
                       if k in ('ttir','ttgir','ptx','cubin')}
    Path('compiler.json').write_text(json.dumps(results))


def interpret():
    import numpy as np
    import triton
    import kernels119
    # A complete contiguous CPU allocation. Only storage and shape access are
    # supplied here. The interpreter computes every address, mask and value.
    class Buffer:
        dtype='float32'
        def __init__(self,a=None):
            self.array=a
        def data_ptr(self):
            return self.array.ctypes.data
        def cpu(self):
            return self
        def untyped_storage(self):
            return self
        def storage_offset(self):
            return 0
        def size(self):
            return self.array.shape
        def stride(self):
            return tuple(s//4 for s in self.array.strides)
        def new_empty(self,n,device):
            assert n==0 and device=='cpu'
            return Buffer()
        def set_(self,storage,offset,size,stride):
            assert offset==0 and storage.size()==size and storage.stride()==stride
            self.array=storage.array
        def copy_(self,other):
            np.copyto(self.array,other.array)

    rows=[]
    for r,w in [(3,13),(5,128),(7,257),(11,4099)]:
        p=w+5
        t=np.arange(r*p,dtype=np.int32).reshape(r,p)
        x=((t%31)-14).astype(np.float32)/8
        dy=((t%13)-6).astype(np.float32)/4
        x[0,0]=25
        prob=np.full((r,p),-99.,dtype=np.float32)
        grad=prob.copy()
        kind='single' if w<=128 else 'multi'
        forward=getattr(kernels119,f'_softmax_{kind}_block_forward_kernel')
        backward=getattr(kernels119,f'_softmax_{kind}_block_backward_kernel')
        forward[(r,)](Buffer(prob),p,Buffer(x),p,w,128)
        backward[(r,)](Buffer(dy),p,Buffer(prob),p,Buffer(grad),p,w,128)
        assert (prob[:,w:]==-99).all() and (grad[:,w:]==-99).all()
        import base64
        rows.append(dict(shape=[r,w],inputs=digest(x.tobytes()+dy.tobytes()),
                         output=base64.b64encode(prob.tobytes()+grad.tobytes()).decode()))
    print(json.dumps(dict(version=triton.__version__,rows=rows,compiler=json.loads(Path('compiler.json').read_bytes()),
                          source=digest(Path('kernels119.py').read_bytes()),nvidia_execution=False),indent=2))


def run():
    import io
    import subprocess
    import tarfile
    from nvrtc import IMAGE
    here=Path(__file__).parent
    archive=io.BytesIO()
    with tarfile.open(fileobj=archive,mode='w') as tar:
        import ast
        text=Path('.cache/round48/liger/src/liger_kernel/ops/softmax.py').read_bytes()
        assert digest(text)=='a55d52499d2496a87665bcbaf2faa573b61138c68066164395a96653639a52a6'
        body=b'import triton\nimport triton.language as tl\n'
        for fn in ast.parse(text).body:
            if isinstance(fn,ast.FunctionDef) and fn.name.endswith('_kernel'):
                body+=b''.join(text.splitlines(True)[fn.decorator_list[0].lineno-1:fn.end_lineno])
        member=tarfile.TarInfo('kernels119.py')
        member.size=len(body)
        tar.addfile(member,io.BytesIO(body))
        files=[Path(__file__)]
        for package,sha in WHEELS.items():
            path,=Path('.cache/round118/linux').glob(package+'-*.whl')
            assert digest(path.read_bytes())==sha
            files.append(path)
        for file in files:
            tar.add(file,arcname=file.name)
    out=subprocess.check_output(['docker','run','--rm','--network','none','--pull','never',
                                  '--platform','linux/amd64','--cap-drop=ALL','--security-opt=no-new-privileges',
                                  '-i',IMAGE,'sh','-ec','cd /tmp; tar --no-same-owner -xf -; '
                                  'python -m pip install --no-index --no-deps --no-cache-dir -q *.whl >&2; '
                                  'python triton_check.py compile; TRITON_INTERPRET=1 python triton_check.py cpu'],
                                 input=archive.getvalue(),timeout=240)
    result=json.loads(out)
    import base64
    for row in result['rows']:
        raw=base64.b64decode(row.pop('output'))
        row['digest']=digest(raw)
        Path(f".cache/round119/ref-{row['shape'][1]}.bin").write_bytes(raw)
    result.update(wheels=WHEELS,image=IMAGE)
    print(result['version'],len(result['rows']),list(result['compiler']))
    Path('outputs/round119/triton.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    if sys.argv[1:]==['compile']:
        compile_kernel()
    elif sys.argv[1:]==['cpu']:
        interpret()
    else:
        run()
