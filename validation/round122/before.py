"""Compile the same inputs against the archived v0.19 runtime without submitting work."""
import ast
import json
from pathlib import Path
import sys
import torch
import metalport
from metalport.compiler import cuda, TritonKernel, compile_attention, use_compiler
from metalport.compiler.extension import resolve
from metalport.cupy_ops import RawModule
from metalport.runtime import Unsupported
from host import CPP, HOST, DEVICE
from cuda122 import HERE, OUT

assert Path(metalport.__file__).resolve().parent == Path('.cache/round122/before/metalport').resolve()
checks = {}


def probe(label, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except Unsupported as exc:
        checks[label] = str(exc).splitlines()[0][:110]
    except TypeError as exc:
        if label != 'module' or 'name_expressions' not in str(exc):
            raise
        checks[label] = 'No name_expressions parameter'
    else:
        checks[label] = None


with use_compiler():
    for stem, name in [('shared','tally'), ('shuffle','warp_sum'), ('cas','elect')]:
        probe(name, cuda, (HERE/(stem+'.cu')).read_text(), name)
    for export in json.loads(Path(sys.argv[1]).read_bytes()):
        probe(export['name']+str(export['warps']), TritonKernel, export)
    probe('link', resolve, CPP, [HOST,DEVICE], ['apply'], {})
    tree = ast.parse((HERE/'module122.py').read_text())
    code = ast.literal_eval(next(n.value for n in tree.body if isinstance(n, ast.Assign)))
    probe('module', RawModule, code=code, options=('-std=c++17','-DSHIFT=3'),
          name_expressions=('ops::iterate<float,3>','ops::iterate<half,5>'))
    slopes = torch.linspace(.001,.03,4)
    probe('capture', compile_attention, lambda s,b,h,i,j: s+slopes[h]*(j-i))
print(checks)
(OUT/'before.json').write_text(json.dumps(checks,indent=2)+'\n')
