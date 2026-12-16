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
    from tiles118 import tiled
    sig=dict(zip(tiled.arg_names,['*fp32','i32','*fp32','i32','*fp32','i32','i32','constexpr']))
    src=ASTSource(tiled,signature=sig,constexprs={'B':128})
    results={}
    for cap in (75,89):
        binary=compile(src,target=GPUTarget('cuda',cap,32))
        assert '.entry tiled(' in binary.asm['ptx']
        results[cap]={k:digest(v if isinstance(v,bytes) else v.encode()) for k,v in binary.asm.items()
                      if k in ('ttir','ttgir','ptx','cubin')}
    Path('compiler.json').write_text(json.dumps(results))


def interpret():
    import numpy as np
    import triton
    from tiles118 import tiled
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
    for r,w in [(1,13),(3,128),(5,257),(127,4099)]:
        p=w+5
        t=np.arange(r*p,dtype=np.int32).reshape(r,p)
        x=((t%31)-14).astype(np.float32)/8
        y=((t%13)-6).astype(np.float32)/4
        out=np.full((r,p),-99.,dtype=np.float32)
        tiled[(r,)](Buffer(x),p,Buffer(y),p,Buffer(out),p,w,128)
        np.testing.assert_array_equal(out[:,:w],((x-y)**2+x*.5)[:,:w])
        assert (out[:,w:]==-99).all()
        rows.append(dict(shape=[r,w],digest=digest(out.tobytes())))
    print(json.dumps(dict(version=triton.__version__,rows=rows,compiler=json.loads(Path('compiler.json').read_bytes()),
                          source=digest(Path('tiles118.py').read_bytes()),nvidia_execution=False),indent=2))


def run():
    import io
    import subprocess
    import tarfile
    from nvrtc import IMAGE
    here=Path(__file__).parent
    archive=io.BytesIO()
    with tarfile.open(fileobj=archive,mode='w') as tar:
        files=[Path(__file__),here/'callers/tiles118.py']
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
    result.update(wheels=WHEELS,image=IMAGE)
    print(result['version'],len(result['rows']),list(result['compiler']))
    Path('outputs/round118/triton.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    if sys.argv[1:]==['compile']:
        compile_kernel()
    elif sys.argv[1:]==['cpu']:
        interpret()
    else:
        run()
