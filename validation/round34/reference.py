"""Extract only the pinned pure Torch reference functions. No native extension import."""
import ast
import hashlib
import tarfile
from pathlib import Path
from collections.abc import Sequence
from math import prod
import torch

ROOT=Path(__file__).resolve().parents[2]
B=ROOT/'.cache/round34'
PIN='8d862d62c4bfd8754643898916128b5bddc57d055a13610f2803b16a928d2a66'


def reference():
    path=B/'bnb.tgz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==PIN
    with tarfile.open(path) as t:
        def read(name):
            return ast.parse(t.extractfile('bitsandbytes-0.48.2/bitsandbytes/'+name+'.py').read()).body
        env=dict(Sequence=Sequence,torch=torch,prod=prod)
        def add(n):
            exec(compile(ast.Module([n],[]),'reference','exec'),env)
        for n in read('backends/utils'):
            if isinstance(n,ast.Assign) and ast.unparse(n.targets[0]) in ('_NF4_QUANT_TABLE','_FP4_QUANT_TABLE','CODE'):
                add(n)
        for n in read('functional'):
            if isinstance(n,ast.FunctionDef) and n.name in ('create_dynamic_map','get_4bit_type'):
                add(n)
        for n in read('backends/default/ops'):
            if isinstance(n,ast.FunctionDef) and n.decorator_list and isinstance(n.decorator_list[0],ast.Call) and ast.unparse(n.decorator_list[0].func)=='register_kernel':
                k=n.decorator_list[0].args[0].value.split('::')[-1]
                if k in ('int8_vectorwise_quant','quantize_4bit','dequantize_4bit','quantize_blockwise','dequantize_blockwise'):
                    n.decorator_list=[]
                    add(n)
                    env[k]=env['_']
    return env
