"""Explicit, task-local opt in. No monkeypatches to torch, CuPy or Triton."""
import ast
from dataclasses import replace
from contextlib import contextmanager
from .._compiler_state import _active, enabled
from contextvars import ContextVar
import hashlib
import inspect
from pathlib import Path

from .frontend import from_llvm
from .ir import require


_command = ContextVar('metalport_triton_command',default=None)


@contextmanager
def use_compiler(*artifacts, triton_command=None):
    """Enable Clang for trusted projects and register trusted upstream Triton exports."""
    table = {}
    for artifact in artifacts:
        try:
            obj = TritonKernel(artifact)
        except (TypeError,KeyError,ValueError,AttributeError) as exc:
            raise ValueError('Invalid Triton export') from exc
        require(isinstance(artifact.get('digest'),str) and len(artifact['digest'])==64,
                'Missing Triton source digest')
        key = artifact['digest'], artifact['name']
        require(key not in table, 'Duplicate Triton export')
        table[key] = obj
    token = _active.set(table)
    config = _command.set(triton_command)
    try:
        yield
    finally:
        _command.reset(config)
        _active.reset(token)


class TritonKernel:
    def __init__(self, export):
        require(export['version']=='3.5.1' and type(export['warps']) is int, 'Unsupported Triton ABI')
        self.kernel = from_llvm(export['llvm'], export['name'], triton_warps=export['warps'])
        self.signature = inspect.Signature(
            inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for name, _ in export['args'])
        self.constants = dict(export['constants'])
        self.fusion = export.get('fusion',True)
        kinds = {'fp32':'float', 'i32':'i32','fp16':'half','bf16':'bfloat'}
        params=[]
        types=[k for n,k in export['args'] if k!='constexpr']
        require(len(types)==len(self.kernel.parameters) and
                set(self.constants)=={n for n,k in export['args'] if k=='constexpr'},
                'Wrong Triton export signature')
        for kind,(role,ir) in zip(types,self.kernel.parameters):
            pointer=kind.startswith('*')
            scalar=kinds.get(kind.removeprefix('*'))
            require(pointer==(role!='scalar') and scalar is not None and
                    (ir==scalar or pointer and (ir in ('bfloat','half'))==(scalar in ('bfloat','half'))),
                    'Triton storage width or scalar mismatch')
            params.append((role,scalar))
        self.kernel=replace(self.kernel,parameters=tuple(params))

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            warps = kwargs.pop('num_warps',self.kernel.warps)
            require(kwargs.pop('enable_fp_fusion',self.fusion) is self.fusion,'Wrong fusion setting')
            require(type(warps) is int and warps==self.kernel.warps, 'Wrong specialization')
            bound = self.signature.bind(*args,**kwargs).arguments
            for name, value in self.constants.items():
                require(type(bound[name]) is type(value) and value==bound[name], 'Wrong constexpr')
            shape = grid(dict(bound)) if callable(grid) else grid
            values = [v for n,v in bound.items() if n not in self.constants]
            self.kernel.launch(shape, (warps*32,), values)
        return launch


def bind(digest, name):
    table = _active.get()
    require(table is not None and (digest,name) in table, 'No matching Triton export')
    return table[digest,name]


def cdiv(n, d):
    return (n+d-1)//d


def route(tree, plan, path):
    table = _active.get()
    command = _command.get()
    if not table and not command:
        return False
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    names = {n for key,n in table if key==digest}
    if command and any(isinstance(s,ast.Import) and any(i.name=='triton' for i in s.names) for s in tree.body):
        from .jit import compile_triton, _definitions
        for name in _definitions(Path(path).read_text()):
            if name not in names:
                table[digest,name]=compile_triton(path,name,command=command)
                names.add(name)
    if not names:
        return False
    # Replace definitions by symbol. The kernel bodies have already been compiled upstream.
    body = []
    imported = set()
    for node in tree.body:
        if isinstance(node,ast.Import) and len(node.names)==1:
            item = node.names[0]
            if item.name=='triton.language':
                continue
            if item.name=='triton':
                item.asname = item.asname or 'triton'
                imported.add(item.asname)
                item.name = 'metalport.compiler.session'
        if isinstance(node,ast.FunctionDef) and node.name in names:
            require(len(node.decorator_list)==1, 'Expected a plain Triton JIT entry')
            dec = node.decorator_list[0]
            if command and isinstance(dec,ast.Call):
                dec=dec.func
            require(isinstance(dec,ast.Attribute) and dec.attr=='jit'
                    and isinstance(dec.value,ast.Name) and dec.value.id in imported,
                    'Expected @triton.jit')
            call = ast.Call(ast.Attribute(dec.value,'bind',ast.Load()),
                            [ast.Constant(digest),ast.Constant(node.name)],[])
            plan.note(node, 'adapter', 'Triton via upstream LLVM and Metal')
            names.remove(node.name)
            node = ast.copy_location(ast.Assign([ast.Name(node.name,ast.Store())],call),node)
        body.append(node)
    require(not names,'Missing Triton definition')
    tree.body = body
    return True
