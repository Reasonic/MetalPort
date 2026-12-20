"""Standalone upstream exporter. Copy this file alongside trusted JIT modules on Linux."""
import hashlib
import inspect
from pathlib import Path


def export(fn, signature, constants, *, num_warps=4, enable_fp_fusion=True, num_stages=3, divisible_by_16=()):
    import triton
    from triton.compiler import ASTSource, compile
    from triton.backends.compiler import GPUTarget
    if triton.__version__ != '3.5.1':
        raise ValueError('Expected Triton 3.5.1')
    filename = inspect.getsourcefile(fn.fn)
    source = Path(filename).read_bytes()
    signature = dict(zip(fn.arg_names, signature, strict=True))
    # Carry upstream alignment assumptions across the worker boundary.
    attrs = {}
    for name in divisible_by_16:
        if name not in signature or not (signature[name].startswith('*') or signature[name]=='i32'):
            raise ValueError('Expected a pointer or i32 argument')
        attrs[(fn.arg_names.index(name),)] = [('tt.divisibility', 16)]
    binary = compile(ASTSource(fn, signature=signature, constexprs=constants, attrs=attrs),
                     target=GPUTarget('cuda', 89, 32), options={'num_warps':num_warps,'num_stages':num_stages,'enable_fp_fusion':enable_fp_fusion})
    result = dict(version=triton.__version__, name=fn.fn.__name__, args=list(signature.items()),
                constants=constants, warps=num_warps, fusion=enable_fp_fusion, digest=hashlib.sha256(source).hexdigest(),
                stages=num_stages, shared=binary.metadata.shared, llvm=binary.asm['llir'])
    if divisible_by_16:
        result['divisible_by_16'] = list(divisible_by_16)
    return result


def worker():
    """One JSON request on stdin. Run in a trusted Triton toolchain."""
    import json
    import runpy
    import sys
    import tempfile
    request = json.load(sys.stdin)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'jit_program.py'
        path.write_text(request['source'])
        namespace = runpy.run_path(str(path), run_name='jit_program')
        result = export(namespace[request['entry']], request['signature'], request['constants'],
                        num_warps=request['warps'], enable_fp_fusion=request['fusion'],
                        num_stages=request.get('stages',3), divisible_by_16=request.get('divisible_by_16',()))
        print(json.dumps(result))


if __name__=='__main__':
    worker()
