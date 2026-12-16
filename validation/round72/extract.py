"""Verify the original wheel and extract two complete Triton definitions verbatim."""
import ast
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round72'
BASE=ROOT/'.cache/round72'
DIR=BASE/'src'
PIN='cc65aa683de82f4d412374af69188bbdf89609cb687168b458a320dbd709cdf8'
NAMES=('_rms_layernorm_forward','_gemma_rms_layernorm_forward')


def extract():
    wheel=BASE/'unsloth.whl'
    assert hashlib.sha256(wheel.read_bytes()).hexdigest()==PIN
    with zipfile.ZipFile(wheel) as archive:
        src=archive.read('unsloth/kernels/rms_layernorm.py').decode()
    lines=src.splitlines(keepends=True)
    pieces=['import triton\nimport triton.language as tl\n']
    for fn in ast.parse(src).body:
        if isinstance(fn,ast.FunctionDef) and fn.name in NAMES:
            pieces.append(''.join(lines[fn.decorator_list[0].lineno-1:fn.end_lineno]))
    assert len(pieces)==3
    DIR.mkdir(exist_ok=True)
    path=DIR/'norm72.py'
    path.write_text('\n'.join(pieces))
    return path,dict(wheel=PIN,release='2026.12.9',operator=hashlib.sha256(src.encode()).hexdigest(),
                     extracted=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__=='__main__':
    from metalport.compat import prepare
    import metalport
    assert Path(metalport.__file__).resolve().parent==BASE/'before/metalport'
    path,info=extract()
    result=prepare(path)
    print(result['findings'][:2])
    assert result['review_count']
    (OUT/'before.json').write_text(json.dumps(dict(source=info,review=result['review_count']))+'\n')
