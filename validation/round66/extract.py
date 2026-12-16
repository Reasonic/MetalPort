"""Extract exactly the pinned vLLM v0.11.0 operator wrappers for local calls."""
import ast
from pathlib import Path
import hashlib

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'.cache/round66'
OUT=ROOT/'outputs/round66'
DEST=BASE/'standalone'
FILES={'_custom_ops.py':'8ce080429d7f1cd30d55b590e3ba5bb7ed6421c0fbf6668bcd45114e3d3f0e9f',
       'cache_kernels.cu':'49e205125feea06eff689843fd3be833143a85675cbb81ca976f5c2b27137e8a',
       'attention_kernels.cuh':'7d3dba04d33d49dfcd7fc532cae5951a6ed1187ec5ef2ce969bfcaa37aeffb96'}
OPS=('paged_attention_v1','reshape_and_cache','reshape_and_cache_flash')


def extract():
    for file,digest in FILES.items():
        assert hashlib.sha256((BASE/file).read_bytes()).hexdigest()==digest
    src=(BASE/'_custom_ops.py').read_text()
    lines=src.splitlines(keepends=True)
    code=['from typing import Optional\nimport torch\n']
    for fn in ast.parse(src).body:
        if isinstance(fn,ast.FunctionDef) and fn.name in OPS:
            assert not fn.decorator_list
            code.append(''.join(lines[fn.lineno-1:fn.end_lineno]))
    assert len(code)==4
    DEST.mkdir(exist_ok=True)
    p=DEST/'cache66.py'
    p.write_text('\n'.join(code))
    return hashlib.sha256(p.read_bytes()).hexdigest()
