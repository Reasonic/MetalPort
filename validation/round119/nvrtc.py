"""Compile the exact CUDA device sources offline. No driver or execution."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

IMAGE='python@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1'
WHEEL='35b0cc6ee3a9636d5409133e79273ce1f3fd087abb0532d2d2e8fff1fe9efc53'


def inputs():
    from validation.round119.multi import inputs as source
    from metalport.cuda_subset import lower
    code=source()['KERNEL']
    result=[]
    for extra in ('', '        fourth[i]=x*x+y*y;'):
        case=code
        if extra:
            case=case.replace('int n)', 'float *fourth, int n)').replace('sum[i]=x+y;', 'sum[i]=x+y;'+extra)
        assert len(lower(case,'moments').extra_stores)==2+int(bool(extra))
        result.append(('moments',case))
    return result


def compile_all():
    import ctypes as C
    import site
    lib=next(Path(site.getsitepackages()[0]).glob('nvidia/cuda_nvrtc/lib/libnvrtc.so.12*'))
    nv=C.CDLL(str(lib))
    def check(code):
        if code:
            raise RuntimeError(f'NVRTC status {code}')
    major,minor=C.c_int(),C.c_int()
    check(nv.nvrtcVersion(C.byref(major),C.byref(minor)))
    assert (major.value,minor.value)==(12,6)
    rows=[]
    for name,text in json.loads(Path('cases.json').read_bytes()):
        src=text.encode()
        digest=hashlib.sha256(src).hexdigest()
        for arch in (75,89,90):
            program=C.c_void_p()
            check(nv.nvrtcCreateProgram(C.byref(program),src,b'kernel.cu',0,None,None))
            try:
                opts=(C.c_char_p*2)(b'--std=c++17',f'--gpu-architecture=compute_{arch}'.encode())
                status=nv.nvrtcCompileProgram(program,2,opts)
                size=C.c_size_t()
                if status:
                    check(nv.nvrtcGetProgramLogSize(program,C.byref(size)))
                    log=C.create_string_buffer(size.value)
                    check(nv.nvrtcGetProgramLog(program,log))
                    raise RuntimeError(log.value.decode())
                check(nv.nvrtcGetPTXSize(program,C.byref(size)))
                ptx=C.create_string_buffer(size.value)
                check(nv.nvrtcGetPTX(program,ptx))
                assert f'.entry {name}('.encode() in ptx.value
                rows.append(dict(name=name,arch=arch,source=digest,ptx=hashlib.sha256(ptx.value).hexdigest()))
            finally:
                check(nv.nvrtcDestroyProgram(C.byref(program)))
    print(json.dumps(dict(image=IMAGE,wheel=WHEEL,version='12.6',executed=False,rows=rows),indent=2))


def run():
    wheel,=Path('.cache/nvrtc-wheels').glob('nvidia_cuda_nvrtc_cu12-12.6.77-*.whl')
    cases=inputs()
    data=wheel.read_bytes()
    assert hashlib.sha256(data).hexdigest()==WHEEL
    archive=io.BytesIO()
    with tarfile.open(fileobj=archive,mode='w') as tar:
        for name,content in ((wheel.name,data),('compile.py',Path(__file__).read_bytes()),
                             ('cases.json',json.dumps(cases).encode())):
            header=tarfile.TarInfo(name)
            header.size=len(content)
            tar.addfile(header,io.BytesIO(content))
    out=subprocess.check_output(['docker','run','--rm','--network','none','--pull','never',
                                  '--platform','linux/amd64','--cap-drop=ALL','--security-opt=no-new-privileges',
                                  '-i',IMAGE,'sh','-ec','cd /tmp; tar -xf -; '
                                  'python -m pip install --no-index --no-deps --no-cache-dir -q *.whl >&2; '
                                  'python compile.py worker'],input=archive.getvalue(),timeout=180)
    rows=json.loads(out)['rows']
    assert len(rows)==len(cases)*3
    print(len(cases),'device kernels compiled to',len(rows),'PTX programs')
    Path('outputs/round119/nvrtc.json').write_bytes(out)


if __name__=='__main__':
    if sys.argv[1:]==['worker']:
        compile_all()
    else:
        run()
