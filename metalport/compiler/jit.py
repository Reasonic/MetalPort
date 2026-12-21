"""Specialize trusted Python Triton entry points via a local compiler subprocess."""
import ast
from functools import lru_cache
import hashlib
import inspect
import json
import math
import operator
from pathlib import Path
import subprocess
import textwrap

from .ir import require
from . import export_cache
from .session import TritonKernel
from ..runtime import Unsupported


def _validated(payload,source):
    require(type(payload) is dict and type(payload.get('constants')) is dict,
            'Malformed Triton export')
    if 'signature' in source:
        # Pointer width alone cannot distinguish float from integer storage.
        # Bind every argument in source order, including scalar strides.
        fn = _definitions(source['source'])[source['entry']]
        expected = [[a.arg, k] for a, k in zip(fn.args.args, source['signature'], strict=True)]
        require(payload.get('args') == expected, 'Stale Triton argument signature')
    require(payload['name']==source['entry'] and payload['constants']==source['constants']
            and all(type(v) is type(payload['constants'][k]) for k,v in source['constants'].items())
            and payload['warps']==source['warps'] and payload['fusion']==source['fusion']
            and payload.get('stages',3)==source.get('stages',3)
            and payload.get('divisible_by_16',[])==source.get('divisible_by_16',[])
            and payload['digest']==hashlib.sha256(source['source'].encode()).hexdigest(),
            'Stale Triton toolchain response')
    return TritonKernel(payload)


@lru_cache(maxsize=32)
def _specialize(command,request,location=None):
    try:
        source=json.loads(request)
        if location:
            path=export_cache.entry(location,request)
            cached=export_cache.read(path)
            if cached is not None:
                try:
                    return _validated(cached,source)
                except (ValueError,KeyError,TypeError,Unsupported):
                    pass
        job=subprocess.run(command,input=request,capture_output=True,text=True,timeout=120)
        require(job.returncode==0,'Triton toolchain failed: '+job.stderr[-500:])
        compiled=_validated(json.loads(job.stdout),source)
        if location:
            export_cache.write(path,job.stdout)
        return compiled
    except (OSError,subprocess.TimeoutExpired,ValueError,KeyError,TypeError) as exc:
        raise Unsupported('Triton compiler unavailable or invalid result') from exc


_ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
               ast.FloorDiv: operator.floordiv, ast.Div: operator.truediv, ast.Mod: operator.mod,
               ast.LShift: operator.lshift, ast.RShift: operator.rshift,
               ast.BitAnd: operator.and_, ast.BitOr: operator.or_, ast.BitXor: operator.xor,
               ast.Pow: operator.pow}


_COMPARISONS = {ast.Lt: operator.lt, ast.Gt: operator.gt, ast.LtE: operator.le,
                ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne}


def _constant(node, depth=0):
    """Fold bounded scalar arithmetic without evaluating names or calls."""
    require(depth < 12, "Triton constant expression is too deep")
    if isinstance(node, ast.Constant):
        value = node.value
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        arg = _constant(node.operand, depth+1)
        require(type(arg) in (int, float))
        value = -arg if isinstance(node.op, ast.USub) else arg
    elif isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
        a, b = _constant(node.left, depth+1), _constant(node.right, depth+1)
        require(type(a) in (int, float) and type(b) in (int, float))
        if isinstance(node.op, (ast.LShift, ast.RShift, ast.Pow)):
            require(type(b) is int and 0 <= b <= 63, "Invalid exponent or shift")
        try:
            value = _ARITHMETIC[type(node.op)](a, b)
        except (ArithmeticError, TypeError) as exc:
            raise Unsupported("Invalid Triton constant arithmetic") from exc
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Invert, ast.Not)):
        arg = _constant(node.operand, depth+1)
        if isinstance(node.op, ast.Not):
            require(type(arg) is bool)
            value = not arg
        else:
            require(type(arg) is int)
            value = ~arg
    elif isinstance(node, ast.Compare):
        require(len(node.ops) <= 16 and all(type(op) in _COMPARISONS for op in node.ops))
        args = [_constant(n, depth+1) for n in [node.left, *node.comparators]]
        require(all(type(x) in (int, float) for x in args))
        value = all(_COMPARISONS[type(op)](a, b) for op, a, b in zip(node.ops, args, args[1:]))
    elif isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
        require(len(node.values) <= 16)
        args = [_constant(n, depth+1) for n in node.values]
        require(all(type(x) is bool for x in args))
        value = all(args) if isinstance(node.op, ast.And) else any(args)
    elif isinstance(node, ast.IfExp):
        # Validate both branches, including expressions that would short-circuit.
        test = _constant(node.test, depth+1)
        require(type(test) is bool)
        yes, no = _constant(node.body, depth+1), _constant(node.orelse, depth+1)
        value = yes if test else no
    else:
        raise Unsupported("Expected scalar constexpr arithmetic")
    require(type(value) is bool or type(value) is int and -(1<<63) <= value < (1<<64)
            or type(value) is float and math.isfinite(value), "Invalid scalar constexpr")
    return value


def _definitions(text):
    found={}
    for node in ast.parse(text).body:
        if not isinstance(node,ast.FunctionDef) or not 1<=len(node.decorator_list)<=2:
            continue
        d=node.decorator_list[-1]
        fn=d.func if isinstance(d,ast.Call) else d
        if ast.unparse(fn)=='triton.jit':
            if len(node.decorator_list)==2:
                outer=node.decorator_list[0]
                require(isinstance(outer,ast.Call) and ast.unparse(outer.func)=='triton.autotune',
                        'Unsupported JIT wrapper')
            require(node.name not in found,'Duplicate JIT definition')
            found[node.name]=node
    return found


def _inplace_tile(fn):
    """Infer a single contiguous tile for elementwise in-place Triton kernels."""
    loads, stores, ranges = set(), set(), []
    for call in ast.walk(fn):
        if not isinstance(call,ast.Call):
            continue
        op=ast.unparse(call.func)
        if op=='tl.arange':
            ranges.append(call)
        elif op in ('tl.load','tl.store') and call.args:
            pointer=call.args[0]
            if isinstance(pointer,ast.BinOp) and isinstance(pointer.op,ast.Add) and isinstance(pointer.left,ast.Name):
                (loads if op=='tl.load' else stores).add(pointer.left.id)
        elif isinstance(call.func,ast.Attribute) and isinstance(call.func.value,ast.Name) and op.startswith('tl.') and op not in ('tl.sigmoid','tl.program_id','tl.exp','tl.where'):
            return
    if loads & stores and len(ranges)==1:
        args=ranges[0].args
        if len(args)==2 and isinstance(args[0],ast.Constant) and args[0].value==0 and isinstance(args[1],ast.Name):
            return args[1].id


def compile_triton(path,name,*,command,tuning_globals=None,divisible_by_16=()):
    """Specialize on launch. The command must run triton_export.py locally.

    Pass tuning_globals for a local config factory that branches on imported
    platform flags. Only booleans and empty keyword mappings are supported.
    """
    require(isinstance(command,(tuple,list)) and command and all(type(v) is str for v in command),
            'Provide a local Triton compiler argv')
    text=Path(path).read_text()
    defs=_definitions(text)
    if '.' in name:
        owner,_,name=name.partition('.')
        classes=[n for n in ast.parse(text).body if isinstance(n,ast.ClassDef) and n.name==owner]
        require(len(classes)==1 and name not in defs,'Missing or ambiguous kernel class')
        methods=[n for n in classes[0].body if isinstance(n,ast.FunctionDef) and n.name==name]
        require(len(methods)==1 and [ast.unparse(d) for d in methods[0].decorator_list]
                ==['staticmethod','triton.jit'],'Expected a static Triton JIT method')
        method=methods[0]
        method.decorator_list=method.decorator_list[1:]
        defs[name]=method
    require(name in defs,'Missing JIT definition')
    fn=defs[name]
    require(not any((fn.args.kwonlyargs,fn.args.posonlyargs,fn.args.vararg,fn.args.kwarg)),
            'Expected simple positional Triton arguments')
    constexpr={arg.arg for arg in fn.args.args if arg.annotation and ast.unparse(arg.annotation)=='tl.constexpr'}
    defaults={}
    for param,node in zip(reversed(fn.args.args),reversed(fn.args.defaults)):
        require(param.arg in constexpr, 'Expected a constexpr default')
        defaults[param.arg]=_constant(node)
    sig=inspect.Signature(inspect.Parameter(arg.arg,inspect.Parameter.POSITIONAL_OR_KEYWORD,
                          default=defaults.get(arg.arg,inspect.Parameter.empty)) for arg in fn.args.args)
    def bind(args,kwargs):
        bound=sig.bind(*args,**kwargs)
        bound.apply_defaults()
        return bound.arguments
    # Keep original definitions including decorators, excluding unrelated
    # module initializers. The worker gets no tensor data or project directory.
    lines=text.splitlines(keepends=True)
    prefix='import triton\nimport triton.language as tl\n'
    # Preserve only the exact upstream Triton helper import. Project
    # imports and top-level code stay outside the specialization worker.
    if any(isinstance(n,ast.ImportFrom) and not n.level and n.module=='triton.language.extra'
           and any(a.name=='libdevice' and a.asname is None for a in n.names)
           for n in ast.parse(text).body):
        prefix+='from triton.language.extra import libdevice\n'
    if any(isinstance(n,ast.ImportFrom) and not n.level
           and n.module in ('triton.language.extra.libdevice','triton.language.extra.cuda.libdevice')
           and any(a.name=='tanh' and a.asname is None for a in n.names)
           for n in ast.walk(ast.parse(text))):
        prefix+='from triton.language.extra.libdevice import tanh\n'
    # Carry only checked tl.constexpr definitions used by kernel bodies.
    # No package initializer or arbitrary global expression runs in the worker.
    reads={n.id for f in defs.values() for n in ast.walk(f)
           if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)}
    constants=set()
    for stmt in ast.parse(text).body:
        if isinstance(stmt,ast.AnnAssign):
            target=stmt.target
        elif isinstance(stmt,ast.Assign) and len(stmt.targets)==1:
            target=stmt.targets[0]
        else:
            continue
        if not isinstance(target,ast.Name) or target.id not in reads:
            continue
        value=stmt.value
        if not (isinstance(value,ast.Call) and ast.unparse(value.func)=='tl.constexpr'):
            continue
        require(target.id not in constants and len(constants)<64 and not value.keywords and
                len(value.args)==1,'Expected unique scalar global constexpr')
        folded=_constant(value.args[0])
        constants.add(target.id)
        prefix+=target.id+' = tl.constexpr('+repr(folded)+')\n'
    source=prefix+'\n'.join(textwrap.dedent(''.join(lines[n.decorator_list[-1].lineno-1:n.end_lineno])) for n in defs.values())
    tile=_inplace_tile(fn)
    command=tuple(command)
    cache=export_cache.location(command)

    class JIT:
        def __getitem__(self,grid):
            def launch(*args,**options):
                compiled,shape,bound=self.prepare(grid,args,options)
                launch_opts={k:v for k,v in options.items() if k not in bound}
                return compiled[shape](*bound.values(),**launch_opts)
            return launch

        def geometry(self,grid,args,options):
            from .launch import geometry
            if callable(grid):
                params={k:v for k,v in options.items() if k not in ('num_warps','num_stages','enable_fp_fusion')}
                return geometry(grid(dict(bind(args,params))))
            return geometry(grid)

        def prepare(self,grid,args,options):
            import torch
            kwargs=dict(options)
            warps=kwargs.pop('num_warps',4)
            fusion=kwargs.pop('enable_fp_fusion',True)
            stages=kwargs.pop('num_stages',3)
            require(type(stages) is int and 1<=stages<=16,'Invalid stage count')
            require(type(warps) is int and warps in (1,2,4,8,16,32) and type(fusion) is bool)
            bound=bind(args,kwargs)
            kinds=[]
            constants={}
            for key,value in bound.items():
                if key in constexpr:
                    require(type(value) in (int,float,bool),'Scalar constexpr required')
                    constants[key]=value
                    kinds.append('constexpr')
                elif type(value) is torch.Tensor:
                    types={torch.float32:'*fp32',torch.float16:'*fp16',torch.bfloat16:'*bf16',torch.int32:'*i32',torch.int64:'*i64'}
                    require(value.is_mps and value.dtype in types)
                    kinds.append(types[value.dtype])
                else:
                    require(type(value) in (int,float))
                    kinds.append('i32' if type(value) is int else 'fp32')
            # Replicated lanes in a narrow tile read the same in-place
            # buffers before masked stores. Specialize to active warps
            # instead of weakening Metal's per-element ownership checks.
            width=constants.get(tile)
            if 'num_warps' not in options and type(width) is int and width in (32,64):
                warps=width//32
            request=dict(entry=name,source=source,signature=kinds,constants=constants,warps=warps,fusion=fusion)
            if divisible_by_16:
                require(type(divisible_by_16) in (tuple,list) and all(type(x) is str and x in bound
                        and x not in constants for x in divisible_by_16),'Unknown Triton alignment argument')
                request['divisible_by_16']=list(divisible_by_16)
            if stages!=3:
                request['stages']=stages
            compiled=_specialize(command,json.dumps(request,allow_nan=False),cache)
            shape=grid(dict(bound)) if callable(grid) else grid
            return compiled,shape,bound
    if len(fn.decorator_list)==2:
        from .tune import Autotuner,options
        decorator=fn.decorator_list[0]
        if tuning_globals is not None:
            from .config_grid import expand
            decorator=expand(text,decorator,tuning_globals)
        return Autotuner(JIT(),options(decorator,sig,constexpr,grid=tuning_globals is not None))
    return JIT()
