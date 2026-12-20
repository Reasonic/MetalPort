"""Explicit, task-local opt in. No monkeypatches to torch, CuPy or Triton."""
import ast
from dataclasses import replace
from contextlib import contextmanager
from .._compiler_state import _active, enabled, transformers_fp32 as _fp32, reserve_kv as _reserve_kv
from contextvars import ContextVar
import hashlib
import inspect
from pathlib import Path

from .frontend import from_llvm
from .ir import require


_command = ContextVar('metalport_triton_command',default=None)


@contextmanager
def use_compiler(*artifacts, triton_command=None, transformers_fp32=False, reserve_kv=False):
    """Enable Clang for trusted projects and register trusted upstream Triton exports."""
    require(type(transformers_fp32) is bool,'Expected a Boolean precision option')
    require(type(reserve_kv) is bool, "Expected a Boolean cache reservation option")
    table = {}
    for artifact in artifacts:
        try:
            obj = TritonKernel(artifact)
        except (TypeError,KeyError,ValueError,AttributeError) as exc:
            raise ValueError('Invalid Triton export') from exc
        require(isinstance(artifact.get('digest'),str) and len(artifact['digest'])==64,
                'Missing Triton source digest')
        key = artifact['digest'], artifact['name']
        if key not in table:
            table[key] = obj
        else:
            group = table[key]
            if isinstance(group, TritonKernel):
                group = table[key] = _Variants(group)
            group.add(obj)
    token = _active.set(table)
    config = _command.set(triton_command)
    precision = _fp32.set(transformers_fp32)
    reserve = _reserve_kv.set(reserve_kv)
    try:
        yield
    finally:
        _reserve_kv.reset(reserve)
        _fp32.reset(precision)
        _command.reset(config)
        _active.reset(token)


class TritonKernel:
    def __init__(self, export):
        require(export['version']=='3.5.1' and type(export['warps']) is int, 'Unsupported Triton ABI')
        self.kernel = from_llvm(export['llvm'], export['name'], triton_warps=export['warps'],
                                shared_bytes=export.get('shared',0))
        self.signature = inspect.Signature(
            inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for name, _ in export['args'])
        self.constants = dict(export['constants'])
        aligned=export.get('divisible_by_16',[])
        kinds=dict(export['args'])
        require(type(aligned) is list and all(type(n) is str and n in kinds and
                (kinds[n].startswith('*') or kinds[n]=='i32') for n in aligned)
                and len(set(aligned))==len(aligned),'Invalid Triton alignment attributes')
        self.aligned=tuple((name,kinds[name]=='i32') for name in aligned)
        self.fusion = export.get('fusion',True)
        self.stages = export.get('stages',3)
        require(type(self.stages) is int and 1<=self.stages<=16 and type(self.fusion) is bool,
                'Invalid Triton launch options')
        require(all(type(x) in (int,float,bool) for x in self.constants.values()),'Invalid constexpr')
        kinds = {'fp32':'float', 'i32':'i32','i64':'i64','fp16':'half','bf16':'bfloat'}
        params=[]
        types=[k for n,k in export['args'] if k!='constexpr']
        require(len(types)==len(self.kernel.parameters) and
                set(self.constants)=={n for n,k in export['args'] if k=='constexpr'},
                'Wrong Triton export signature')
        for kind,(role,ir) in zip(types,self.kernel.parameters):
            pointer=kind.startswith('*')
            scalar=kinds.get(kind.removeprefix('*'))
            require(pointer==(role!='scalar') and scalar is not None and
                    (ir==scalar or pointer and role!='atomic' and ir not in ('i64','i8') and scalar!='i64' and (ir in ('bfloat','half'))==(scalar in ('bfloat','half'))),
                    'Triton storage width or scalar mismatch')
            params.append((role,scalar))
        self.kernel=replace(self.kernel,parameters=tuple(params))

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            warps = kwargs.pop('num_warps',self.kernel.warps)
            require(kwargs.pop('num_stages',self.stages)==self.stages,'Wrong stage count')
            require(kwargs.pop('enable_fp_fusion',self.fusion) is self.fusion,'Wrong fusion setting')
            require(type(warps) is int and warps==self.kernel.warps, 'Wrong specialization')
            bound = self.signature.bind(*args,**kwargs).arguments
            for name, value in self.constants.items():
                require(type(bound[name]) is type(value) and value==bound[name], 'Wrong constexpr')
            shape = grid(dict(bound)) if callable(grid) else grid
            if self.aligned:
                import torch
                for name,scalar in self.aligned:
                    value=bound[name]
                    if scalar:
                        require(type(value) is int and value%16==0,'Triton scalar alignment')
                    else:
                        require(type(value) is torch.Tensor and value.layout==torch.strided and
                                value.storage_offset()*value.element_size()%16==0,
                                'Triton pointer alignment')
            values = [v for n,v in bound.items() if n not in self.constants]
            self.kernel.launch(shape, (warps*32,), values)
        return launch


class _Variants:
    """Select one export without evaluating the grid or executing a candidate."""
    def __init__(self, first):
        self.signature = first.signature
        self.items = {}
        self.add(first)

    def add(self, obj):
        require(obj.signature == self.signature, 'Inconsistent exported signatures')
        constants = tuple(sorted((k,type(v),v) for k,v in obj.constants.items()))
        kinds = tuple((role=='scalar',kind) for role,kind in obj.kernel.parameters)
        key = constants, kinds, obj.kernel.warps, obj.stages, obj.fusion
        require(key not in self.items, 'Duplicate Triton export')
        self.items[key] = obj

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            import torch
            import numpy as np
            types = {'float':torch.float32, 'i32':torch.int32,'i64':torch.int64, 'half':torch.float16, 'bfloat':torch.bfloat16}
            scalars = {'float':(float,np.float32), 'i32':(int,np.int32)}
            opts = ('num_warps','num_stages','enable_fp_fusion')
            bound = self.signature.bind(*args,**{k:v for k,v in kwargs.items() if k not in opts}).arguments
            def matches(key):
                constants,kinds,*config = key
                for name,value in zip(opts,config):
                    if name in kwargs and (type(kwargs[name]) is not type(value) or kwargs[name]!=value):
                        return False
                for name,kind,value in constants:
                    if type(bound[name]) is not kind or bound[name]!=value:
                        return False
                fixed = {n for n,_,_ in constants}
                values = [v for n,v in bound.items() if n not in fixed]
                return all(type(v) in scalars[k] if scalar else type(v) is torch.Tensor and v.dtype==types[k]
                           for v,(scalar,k) in zip(values,kinds,strict=True))
            found = [v for k,v in self.items.items() if matches(k)]
            require(len(found)==1, 'Missing or ambiguous Triton specialization')
            return found[0][grid](*args,**kwargs)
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
            from .tune import Autotuner
            count=2 if isinstance(table[digest,node.name],Autotuner) else 1
            require(len(node.decorator_list)==count, 'Unexpected Triton decorators')
            dec = node.decorator_list[-1]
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
