"""Pin the same unmodified upstream vLLM definitions as round 66, adding v2."""
import ast
import hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/'.cache/round75/standalone'
OUT=ROOT/'outputs/round75'


def extract():
    src=(ROOT/'.cache/round66/_custom_ops.py').read_bytes()
    assert hashlib.sha256(src).hexdigest()=='8ce080429d7f1cd30d55b590e3ba5bb7ed6421c0fbf6668bcd45114e3d3f0e9f'
    names=('reshape_and_cache','reshape_and_cache_flash','paged_attention_v2')
    parts=['from typing import Optional\nimport torch\n']
    for fn in ast.parse(src).body:
        if isinstance(fn,ast.FunctionDef) and fn.name in names:
            assert not fn.decorator_list
            parts.append(ast.get_source_segment(src.decode(),fn))
    assert len(parts)==4
    DEST.mkdir(exist_ok=True)
    f=DEST/'partition75.py'
    f.write_text('\n\n'.join(parts)+'\n')
    return hashlib.sha256(f.read_bytes()).hexdigest()
