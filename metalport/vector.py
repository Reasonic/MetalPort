"""Execute checked masked vector programs with resident PyTorch operations."""
from inspect import Parameter, Signature
import math
import operator

import torch

from .padding import pad
from .pair_rows import PairRows,SectionPairs
from .row_rms import RowRMS
from .row_runtime import RowProgram
from .runtime import Adapter, Unsupported, check_inference, dispatch, record


def cdiv(x, y):
    return (x + y - 1) // y


def next_power_of_2(n):
    if type(n) is not int or not 0<n<2**31:
        raise Unsupported("Expected a positive int32 extent")
    return 1<<(n-1).bit_length()


_OPS = {"add":operator.add, "sub":operator.sub, "mul":operator.mul, "div":operator.truediv, "float":torch.Tensor.float,
        "cast":lambda x,y:x.to(y.dtype), "sigmoid":torch.sigmoid, "exp":torch.exp,
        "sqrt":torch.sqrt, "sin":torch.sin, "cos":torch.cos, "tanh":torch.tanh, "abs":torch.abs, "erf":torch.erf}


_OPS.update({name: getattr(operator, name) for name in ("gt","ge","lt","le","eq","ne","neg")})
_OPS.update({"where":torch.where, "half":torch.Tensor.half, "bfloat16":torch.Tensor.bfloat16,
             "floor":torch.floor, "ceil":torch.ceil, "floor":torch.floor, "ceil":torch.ceil, "floor":torch.floor, "ceil":torch.ceil, "rsqrt":torch.rsqrt, "log":torch.log, "log2":torch.log2, "exp2":torch.exp2,
             "minimum":lambda x,y: torch.minimum(x,y) if torch.is_tensor(y) else x.clamp_max(y),
             "maximum":lambda x,y: torch.maximum(x,y) if torch.is_tensor(y) else x.clamp_min(y)})


def _evaluate(inputs, steps, block):
    values = []
    for op, *args in steps:
        if op == "load":
            x = inputs[args[0]].view(-1)
            if block:
                tail = -x.numel() % block
                if tail:
                    x = pad(x, (0, tail), value=args[1])
                x = x.view(-1, block)
            values.append(x)
        elif op=="scale":
            values.append(values[args[0][1]].float()*inputs[args[1]])
        elif op == "reshape":
            x = values[args[0][1]]
            if x[0].numel() != math.prod(args[1]):
                raise Unsupported("Reshape must preserve the per-program element count")
            values.append(x.reshape(len(x), *args[1]))
        elif op in ("sum", "max", "min", "cumsum"):
            x, axis = values[args[0][1]], args[1]
            if x.dtype != torch.float32:
                raise Unsupported("Explicitly promote inputs to FP32 before reducing")
            # Dimension zero belongs to programs. Triton axes refer to lanes only.
            reduce = {"sum":torch.sum, "min":torch.amin, "max":torch.amax, "cumsum":torch.cumsum}[op]
            if axis is None:
                values.append(reduce(x.flatten(1), dim=1))
            else:
                values.append(reduce(x, dim=axis+1))
        else:
            operands = [values[v] if kind!="scalar" else v for kind,v in args]
            if block and len(operands)>1 and op!="cast":
                # Broadcast only within a program, including scalars produced by reductions.
                rank = max(t.ndim for t in operands if torch.is_tensor(t))
                operands = [t.reshape(len(t), *([1]*(rank-t.ndim)), *t.shape[1:])
                            if torch.is_tensor(t) and t.ndim<rank else t for t in operands]
            values.append(_OPS[op](*operands))
    return values


def _result(out, values, result, block, scalar_store):
    y = values[result]
    if block and not scalar_store:
        if y.ndim == 1:
            y = y[:,None]
        if y.ndim != 2 or y.size(1) not in (1, block):
            raise Unsupported("Final store must cover every lane in each block")
        y = y.expand(-1, block).reshape(-1)[:out.numel()]
    return y.to(out.dtype).view_as(out)


def _single(out, inputs, steps, result, block, scalar_store):
    return _result(out, _evaluate(inputs, steps, block), result, block, scalar_store)


def _vector_adapter(out, inputs, steps, idx, block, scalar):
    # Avoid a tensor-sized intermediate per iteration on longer arithmetic chains.
    # Stage offset views. Keep in-place updates, mixed precision and reductions on _single.
    if (out.is_mps and block is None and not scalar and out.dtype==torch.float32
            and 6<=len(steps)<=32
            and all(x is not out for x in inputs.values())
            and all(step[0] in ('load','float','add','mul','sub','sin','cos','exp','log','abs','sqrt','floor','ceil','exp2','log2','floor','ceil','exp2','log2','floor','ceil','exp2','log2')
                    for step in steps)):
        from .row_fusion import shader
        kernel=shader(out.dtype,tuple(inputs),steps,idx,vector=True)
        if kernel is not None:
            def run(destination, sources, *_):
                from .spatial import _base
                target=torch.empty_like(destination) if destination.storage_offset() else destination
                kernel(target,*map(_base,sources.values()),threads=destination.numel())
                return target
            return Adapter("metal",run)
    return Adapter("torch",_single)


class Kernel:
    counted = None

    def __init__(self, variants):
        self.variants = variants
        names, self.sources, self.block, self.length, self.guards = variants[0][0][:5]
        self.signature = Signature(Parameter(n,Parameter.POSITIONAL_OR_KEYWORD) for n in names)

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            if "enable_fp_fusion" not in self.signature.parameters:
                if kwargs.pop("enable_fp_fusion", True) is not True:
                    raise Unsupported("Unsupported Triton launch option")
            params = self.signature.bind(*args,**kwargs).arguments
            n, block = params[self.length], params[self.block]
            if (type(n) is not int or not 0 < n <= 2**31-1 or type(block) is not int or
                    not 0 < block <= 2**20 or block & (block-1) or
                    any(type(params[g]) not in (bool,int) or params[g] not in (0,1) for g in self.guards)):
                raise Unsupported("Expected int32 length, power-of-two block and boolean constexpr guards")
            bits = sum(int(params[g])<<i for i,g in enumerate(self.guards))
            if self.counted is not None:
                key,table=self.counted
                stop=params[key]
                if type(stop) is not int or not 1<=stop<=len(table) or table[stop-1][bits] is None:
                    raise Unsupported("This constexpr loop stop has no validated vector plan")
                regular,half=table[stop-1][bits],None
            else:
                if bits>=len(self.variants) or self.variants[bits] is None:
                    raise Unsupported("This constexpr branch has no validated vector plan")
                regular, half = self.variants[bits]
            shape = grid(dict(params)) if callable(grid) else grid
            if (not isinstance(shape,tuple) or len(shape)!=1 or type(shape[0]) is not int
                    or shape[0] != cdiv(n,block)):
                raise Unsupported("Expected exact 1D grid covering the vector")
            inputs = {name:params[name] for name in self.sources}
            first = inputs[self.sources[0]]
            if not isinstance(first, torch.Tensor):
                raise Unsupported("Expected tensor inputs")
            spec = half if half and first.dtype == torch.float16 else regular
            steps, outputs, reduction = spec[5:]
            sizes = {name: shape[0] if scalar else n for name,_,scalar in outputs}
            for name, expected in {**dict.fromkeys(inputs,n), **sizes}.items():
                t = params[name]
                if (not isinstance(t,torch.Tensor) or t.layout != torch.strided or
                        t.device.type not in ("mps","cpu") or t.device != first.device or
                        t.dtype not in (torch.float16,torch.bfloat16,torch.float32) or t.dtype != first.dtype or
                        t.numel()!=expected or not t.is_contiguous() or t.is_neg()):
                    raise Unsupported("Expected matching contiguous float buffers and correct lengths")
            # Distinct parameters cannot alias a destination. A single parameter
            # may explicitly be both loaded and stored at identical offsets.
            ptrs = {key: params[key].untyped_storage().data_ptr() for key in inputs.keys() | sizes.keys()}
            if any(ptrs[o] == ptrs[t] for o in sizes for t in ptrs if o != t):
                raise Unsupported("Output storage must be separate from other parameters")
            tile = block if reduction else None
            op = "triton.reduce" if reduction else "triton.pointwise"
            if len(outputs) == 1:
                name, idx, scalar = outputs[0]
                out = params[name]
                default = _vector_adapter(out,inputs,steps,idx,tile,scalar)
                result = dispatch(op, default, out, inputs, steps, idx, tile, scalar)
                if result is not out:
                    out.copy_(result)
                return
            check_inference(op, first)
            values = _evaluate(inputs, steps, tile)
            staged = []
            for name, idx, scalar in outputs:
                out = params[name]
                value = _result(out, values, idx, tile, scalar)
                if value.untyped_storage().data_ptr() in ptrs.values():
                    value = value.clone()
                staged.append((out, value))
            for out, value in staged:
                out.copy_(value)
            record(op + "/multi_output")
        return launch


class CountedKernel(Kernel):
    """A launch-bound parameter selects a prevalidated immutable vector plan."""
    def __init__(self, counted):
        self.counted=counted
        sample=next(spec for variants in counted[1] for spec in variants if spec is not None)
        super().__init__(((sample,None),))


def _power(x):
    return type(x) is int and 0 < x <= 2**20 and x & (x-1) == 0


class DeviceOnly:
    def __init__(self,spec):
        pass

    def __call__(self,*args,**kwargs):
        raise Unsupported("A Triton device helper is only valid inside a checked kernel")


class StridedUpdate:
    """Apply a single in-place scalar operation to disjoint strided rows."""
    def __init__(self,spec):
        names,default,self.op=spec
        self.signature=Signature(Parameter(name,Parameter.POSITIONAL_OR_KEYWORD,
            default=1 if default and i==5 else Parameter.empty) for i,name in enumerate(names))

    def __getitem__(self,grid):
        def launch(*args,**kwargs):
            warps=kwargs.pop('num_warps',4)
            bound=self.signature.bind(*args,**kwargs)
            bound.apply_defaults()
            params=bound.arguments
            x,pitch,scalar,width,block,col=params.values()
            shape=grid(dict(params)) if callable(grid) else grid
            if (type(shape) is not tuple or len(shape)!=1
                    or not all(type(n) is int and 0<n<2**31 for n in (shape[0],pitch,width,block,col,warps))
                    or block>65536 or block&(block-1) or warps not in (1,2,4,8,16,32)
                    or cdiv(width,block)*block>=2**31 or pitch<1+(width-1)*col):
                raise Unsupported("Expected disjoint positive row strides and a covering grid")
            if (not all(type(t) is torch.Tensor and t.layout==torch.strided and not t.is_nested
                        and not t.is_neg() and not t.is_conj() and not t.requires_grad for t in (x,scalar))
                    or x.device.type not in ('cpu','mps') or x.device!=scalar.device
                    or x.dtype not in (torch.float32,torch.float16,torch.bfloat16) or scalar.dtype!=x.dtype
                    or x.shape!=(shape[0],width) or x.stride()!=(pitch,col) or scalar.numel()!=1
                    or x.untyped_storage().data_ptr()==scalar.untyped_storage().data_ptr()
                    or x.storage_offset()+(shape[0]-1)*pitch+(cdiv(width,block)*block-1)*col>=2**31
                    or scalar.storage_offset()>=2**31):
                raise Unsupported("Expected a writable pitched matrix and disjoint resident scalar")
            check_inference('triton.rows/strided',x)
            {'mul':x.mul_, 'add':x.add_, 'sub':x.sub_}[self.op](scalar.reshape(()))
            record('triton.rows/strided')
        return launch


class RowLoop:
    """Dispatch the checked variants of a full-width block loop."""
    def __init__(self,spec):
        names,self.flag,default,plans=spec
        self.signature=Signature(Parameter(k,Parameter.POSITIONAL_OR_KEYWORD,
            default=default if k==self.flag and default is not None else Parameter.empty) for k in names)
        self.variants=tuple(RowPointwise(plan,loop=True) for plan in plans)

    def __getitem__(self,grid):
        def launch(*args,**kwargs):
            warps=kwargs.pop('num_warps',4)
            bound=self.signature.bind(*args,**kwargs)
            bound.apply_defaults()
            params=bound.arguments
            enabled=params.pop(self.flag) if self.flag else False
            if type(enabled) is not bool:
                raise Unsupported("Expected a boolean row loop specialization")
            shape=grid(dict(params,**({self.flag:enabled} if self.flag else {}))) if callable(grid) else grid
            self.variants[enabled][shape](**params,num_warps=warps)
            record('triton.rows/loop')
        return launch


class RowPointwise:
    """Masked pointwise rows with independently checked pitches and column grids."""
    def __init__(self,spec,*,loop=False):
        self.loop=loop
        (names,self.sources,self.block,self.width,self.strides,self.steps,
         self.outputs,self.uniforms,self.columns,self.packed)=spec
        self.signature=Signature(Parameter(k,Parameter.POSITIONAL_OR_KEYWORD) for k in names)

    def __getitem__(self,grid):
        def launch(*args,**kwargs):
            warps=kwargs.pop('num_warps',4)
            params=self.signature.bind(*args,**kwargs).arguments
            width,block=params[self.width],params[self.block]
            shape=grid(dict(params)) if callable(grid) else grid
            if (not _power(warps) or warps>32 or not _power(block)
                    or type(width) is not int or not 0<width<2**31
                    or not isinstance(shape,tuple) or len(shape)!=1+int(self.columns)
                    or (self.columns and (type(shape[1]) is not int or shape[1]!=cdiv(width,block)))
                    or (not self.columns and not self.loop and width>block)
                    or type(shape[0]) is not int or not 0<shape[0]<2**31):
                raise Unsupported("Expected the exact row and column grid with power-of-two blocks")
            for key in self.uniforms:
                v=params[key]
                if type(v) is not float or not math.isfinite(v) or abs(v)>3.4e38:
                    raise Unsupported("Expected a finite FP32 scale")
            dest,index,_=self.outputs[0]
            out=params[dest.removesuffix('#')]
            if not isinstance(out,torch.Tensor) or out.device.type not in ('cpu','mps'):
                raise Unsupported("Expected an MPS or CPU output")
            rows=shape[0]
            for key,step in self.strides:
                x,stride=params[key],params[step]
                span=width*(2 if key in self.packed else 1)
                if (not isinstance(x,torch.Tensor) or x.layout!=torch.strided or x.is_neg()
                        or x.dtype not in (torch.float32,torch.float16,torch.bfloat16)
                        or x.dtype!=out.dtype or x.device!=out.device or x.shape!=(rows,span)
                        or type(stride) is not int or not span<=stride<2**31
                        or x.stride()!=(stride,1) or (rows-1)*stride+span-width+cdiv(width,block)*block>=2**31):
                    raise Unsupported("Invalid row shape, pitch, dtype or placement")
            ptrs={k:params[k].untyped_storage().data_ptr() for k,_ in self.strides}
            writes={k.removesuffix('#') for k,_,_ in self.outputs}
            for key in writes:
                for other in ptrs:
                    if key==other or ptrs[key]!=ptrs[other]:
                        continue
                    if (key not in self.packed or other not in self.packed or other in writes
                            or params[key] is not params[other]):
                        raise Unsupported("Unsafe alias between row parameters")
            check_inference('triton.rows',out)
            if (not self.packed and out.is_mps and not self.uniforms
                    and (self.loop or any(s[0]=='tanh' for s in self.steps))
                    and len(set(ptrs.values()))==len(ptrs)):
                from .row_fusion import packed_shader
                layout=tuple((key,i,False) for i,key in enumerate(ptrs))
                tensors=[params[k] for k in ptrs]
                pitched=any(t.storage_offset() or not t.is_contiguous() for t in tensors)
                spans=[t.storage_offset()+(rows-1)*t.stride(0)+width for t in tensors]
                if max(spans)<2**31:
                    fn=packed_shader(out.dtype,layout,self.steps,self.outputs,pitched=pitched)
                    if fn is not None:
                        # Bind each storage from element zero. Explicit offsets avoid
                        # depending on noncontiguous buffer handling by the driver.
                        extra=[]
                        if pitched:
                            for t in tensors:
                                extra.extend((t.stride(0),t.storage_offset()))
                            tensors=[t.as_strided((end,),(1,),0) for t,end in zip(tensors,spans)]
                        fn(*tensors,*extra,width,threads=rows*width)
                        record('triton.rows/pitched_metal' if pitched else 'triton.rows/math_metal')
                        return
            if self.packed:
                record('triton.rows/packed')
                if (out.is_mps and not self.uniforms
                        and all(params[k].is_contiguous() and not params[k].storage_offset() for k in ptrs)):
                    from .row_fusion import packed_shader
                    tensors=[]
                    indices={}
                    layout=[]
                    for key in ptrs:
                        t=params[key]
                        if id(t) not in indices:
                            indices[id(t)]=len(tensors)
                            tensors.append(t)
                        layout.append((key,indices[id(t)],key in self.packed))
                    fn=packed_shader(out.dtype,tuple(layout),self.steps,self.outputs)
                    if fn is not None:
                        fn(*tensors,width,threads=rows*width)
                        record('triton.rows/packed_metal')
                        return
                for key in self.packed:
                    params[key],params[key+'#']=params[key].split(width,dim=1)
            if (not self.packed and out.is_mps and out.is_contiguous() and not out.storage_offset()
                    and len(self.outputs)==1 and dest not in self.sources and not self.uniforms):
                from .row_fusion import shader
                from .spatial import _base
                fn=shader(out.dtype,self.sources,self.steps,index)
                if fn is not None:
                    fn(out,*(_base(params[k]) for k in self.sources),threads=out.numel())
                    record('triton.rows/metal')
                    return
            inputs={k:params[k].contiguous() for k in self.sources}
            inputs.update({k:params[k] for k in self.uniforms})
            # No cross-lane operation is admitted. Masked tail lanes are never materialized.
            values=_evaluate(inputs,self.steps,None)
            staged=[]
            for key,idx,_ in self.outputs:
                value=_result(params[key],values,idx,None,False)
                if value.untyped_storage().data_ptr() in ptrs.values():
                    value=value.clone()
                staged.append((params[key],value))
            for output,value in staged:
                output.copy_(value)
            record('triton.rows/torch')
        return launch


def _matmul(a, b):
    # The reviewed kernel accumulates in FP32 and explicitly casts its store.
    return torch.mm(a.float(), b.float()).half()


def _softmax(x):
    return x.softmax(-1)


def _buffers(out, *inputs):
    if (out.device.type not in ("cpu", "mps") or not out.is_contiguous() or
            any(t.device != out.device or t.dtype != out.dtype or t.ndim != 2 or
                t.layout != torch.strided or t.is_neg() or min(t.shape) < 1 or
                max(t.stride()) * max(t.shape) >= 2**31 for t in (out, *inputs)) or
            any(t.untyped_storage().data_ptr() == out.untyped_storage().data_ptr() for t in inputs)):
        raise Unsupported("Expected matching dense 2D buffers, 32-bit indexing and a separate output")


class Tile:
    """Rebind original argument names but check the full launch before dispatch."""
    def __init__(self, spec):
        self.kind, names = spec
        self.signature = Signature(Parameter(n, Parameter.POSITIONAL_OR_KEYWORD) for n in names)

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            params = self.signature.bind(*args, **kwargs).arguments
            shape = grid(dict(params)) if callable(grid) else grid
            if (not isinstance(shape, tuple) or len(shape) != 1 or
                    type(shape[0]) is not int or not 0 < shape[0] < 2**31):
                raise Unsupported("Expected positive 1D grid")
            values = tuple(params.values())
            if self.kind == "row_softmax":
                out, x, sx, sy, m, n, block, stages = values
                _buffers(out, x)
                if (any(type(v) is not int for v in values[2:]) or
                        x.dtype not in (torch.float16, torch.float32) or
                        (m, n) != x.shape or out.shape != x.shape or
                        x.stride() != (sx, 1) or out.stride() != (sy, 1) or
                        sx < n or not _power(block) or block < n or stages <= 0):
                    raise Unsupported("Invalid row softmax shape, stride or launch configuration")
                result = dispatch("triton.row_softmax", Adapter("torch", _softmax), x)
            elif self.kind == "grouped_matmul":
                a, b, out, m, n, k = values[:6]
                bm, bn, bk, group, activation = values[-5:]
                _buffers(out, a, b)
                if (any(type(v) is not int for v in values[3:-1]) or
                        a.dtype != torch.float16 or (m,k) != a.shape or (k,n) != b.shape or
                        (m,n) != out.shape or values[6:12] != a.stride()+b.stride()+out.stride() or
                        min(values[6:12]) <= 0 or group <= 0 or activation != "" or
                        not all(_power(v) and v >= 16 for v in (bm,bn,bk)) or
                        max(bm*bn, bm*bk, bk*bn) > 2**20 or
                        shape[0] != cdiv(m,bm)*cdiv(n,bn)):
                    raise Unsupported("Expected FP16 grouped GEMM, matching strides, complete grid, no activation")
                result = dispatch("triton.grouped_matmul", Adapter("fp32", _matmul), a, b,
                                  output_shape=(m,n))
            else:
                raise Unsupported("Unknown tile program")
            out.copy_(result)
        return launch


def _matrix(a, b, activation):
    acc = torch.matmul(a.float(), b.float())
    if activation == "relu":
        acc = torch.relu(acc)
    elif activation == "silu":
        acc = torch.nn.functional.silu(acc)
    elif activation == "sigmoid":
        acc = torch.sigmoid(acc)
    elif activation != "identity":
        raise Unsupported("Unknown matrix epilogue")
    return acc.to(a.dtype)


def _matrix_layout(t, shape, padded, output):
    if (not isinstance(t, torch.Tensor) or t.layout != torch.strided or t.is_neg()
            or t.shape != shape or t.device.type not in ("mps","cpu")
            or t.dtype not in (torch.float16, torch.bfloat16)):
        raise Unsupported("Expected dense FP16 or BF16 matrix with matching dimensions")
    if min(t.stride()) < 0 or sum((n-1)*s for n,s in zip(padded,t.stride())) >= 2**31:
        raise Unsupported("Matrix indexing exceeds the signed 32-bit contract")
    if output:
        # A positive stride spanning all lower axes proves each store is unique.
        span = 1
        for stride, size in sorted(zip(t.stride(),shape)):
            if size>1 and stride < span:
                raise Unsupported("Cannot prove distinct output addresses")
            span += stride*(size-1)


class Matrix:
    """Execute the checked two-axis and batched Triton product contracts."""
    def __init__(self, spec):
        names, self.batch, self.activation = spec
        self.signature = Signature(Parameter(n, Parameter.POSITIONAL_OR_KEYWORD) for n in names)

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            params = self.signature.bind(*args, **kwargs).arguments
            a,b,out,m,n,k,*strides,bm,bn,bk = params.values()
            shape = grid(dict(params)) if callable(grid) else grid
            if (not isinstance(shape,tuple) or len(shape)!=2+int(self.batch)
                    or any(type(v) is not int or not 0<v<2**31 for v in (m,n,k,*shape))
                    or any(type(v) is not int or not 0<=v<2**31 for v in strides)
                    or any(not _power(v) or v<16 for v in (bm,bn,bk))
                    or max(bm*bn,bm*bk,bn*bk)>2**20 or shape[:2]!=(cdiv(m,bm),cdiv(n,bn))):
                raise Unsupported("Expected a complete matrix grid and valid tile sizes")
            prefix = shape[2:]
            pm,pn,pk = shape[0]*bm,shape[1]*bn,cdiv(k,bk)*bk
            if max(pm,pn,pk)>=2**31:
                raise Unsupported("Padded matrix dimensions exceed signed 32-bit indexing")
            _matrix_layout(a, prefix+(m,k), prefix+(pm,pk), False)
            _matrix_layout(b, prefix+(k,n), prefix+(pk,pn), False)
            _matrix_layout(out, prefix+(m,n), prefix+(pm,pn), True)
            if (tuple(strides)!=a.stride()+b.stride()+out.stride()
                    or any(t.device!=a.device or t.dtype!=a.dtype for t in (b,out))
                    or any(out.untyped_storage().data_ptr()==t.untyped_storage().data_ptr() for t in (a,b))):
                raise Unsupported("Expected matching strides, device, dtype and independent output storage")
            y = dispatch("triton.matrix", Adapter("fp32", _matrix), a,b,self.activation,output_shape=out.shape)
            out.copy_(y)
        return launch


# Bound auxiliary score and mask tensors even for long vocabulary rows.
_SOFTMAX_ELEMENTS = 1 << 20


def _row_softmax(x, out, lengths, causal):
    rows, width = x.shape
    budget = _SOFTMAX_ELEMENTS
    step = max(1, budget//width)
    for first in range(0, rows, step):
        end = min(first+step,rows)
        cutoff = lengths[first:end,None] if lengths is not None else None
        if causal:
            cutoff = torch.arange(first+1,end+1,device=x.device,dtype=torch.int32)[:,None]

        def scores(col):
            values = x[first:end,col:col+budget].float()
            if cutoff is None:
                return values, None
            index = torch.arange(col,col+values.shape[1],device=x.device,dtype=torch.int32)
            hidden = index >= cutoff
            return values.masked_fill(hidden,-math.inf), hidden

        if width <= budget:
            data,hidden = scores(0)
            prob = data.softmax(-1)
            if hidden is not None:
                prob.masked_fill_(hidden,0)
            out[first:end].copy_(prob)
            continue
        # A row exceeds the temporary allocation limit. Reduce across chunks
        # before normalizing, so no tile can acquire its own probability mass.
        peak = x.new_full((1,1),-math.inf,dtype=torch.float32)
        for col in range(0,width,budget):
            peak = torch.maximum(peak,scores(col)[0].amax(1,keepdim=True))
        total = torch.zeros_like(peak)
        for col in range(0,width,budget):
            total.add_((scores(col)[0]-peak).exp().sum(1,keepdim=True))
        for col in range(0,width,budget):
            data,hidden = scores(col)
            prob = (data-peak).exp()/total
            if hidden is not None:
                prob.masked_fill_(hidden,0)
            out[first:end,col:col+budget].copy_(prob)


class RowSoftmax:
    """Checked 1D row launches, including stable three-pass kernels."""
    def __init__(self, spec):
        names,self.mask,self.loop = spec
        self.signature = Signature(Parameter(n,Parameter.POSITIONAL_OR_KEYWORD) for n in names)

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            params = self.signature.bind(*args,**kwargs).arguments
            x,out,*mask,sx,sy,width,block = params.values()
            shape = grid(dict(params)) if callable(grid) else grid
            if (not isinstance(x,torch.Tensor) or x.ndim!=2 or not isinstance(out,torch.Tensor)
                    or any(type(n) is not int or not 0<n<2**31 for n in (sx,sy,width))
                    or not _power(block) or (not self.loop and width>block)
                    or not isinstance(shape,tuple) or len(shape)!=1 or type(shape[0]) is not int
                    or shape!=(x.shape[0],) or not 0<shape[0]<2**31):
                raise Unsupported("Expected one program per row and a valid softmax block")
            padded = cdiv(width,block)*block
            for tensor,pitch in ((x,sx),(out,sy)):
                if (tensor.device.type not in ('cpu','mps') or tensor.device!=x.device
                        or tensor.layout!=torch.strided or tensor.is_neg() or tensor.dtype!=x.dtype
                        or tensor.dtype not in (torch.float32,torch.float16,torch.bfloat16)
                        or tensor.shape!=(shape[0],width) or tensor.stride()!=(pitch,1)
                        or pitch<width or (shape[0]-1)*pitch+padded>=2**31):
                    raise Unsupported("Expected matching, nonoverlapping float rows with unit column stride")
            lengths = mask[0] if mask else None
            if self.mask=='length' and (not isinstance(lengths,torch.Tensor) or lengths.dtype!=torch.int32
                    or lengths.device!=x.device or lengths.shape!=shape or lengths.layout!=torch.strided
                    or lengths.stride()!=(1,) or lengths.is_neg()):
                raise Unsupported("Expected one contiguous int32 prefix length per row")
            if any(out.untyped_storage().data_ptr()==t.untyped_storage().data_ptr() for t in (x,*mask)):
                raise Unsupported("Softmax needs independent output storage")
            check_inference("triton.softmax",x)
            _row_softmax(x,out,lengths,self.mask=='causal')
            record("triton.softmax/"+self.mask)
        return launch


class Autotuned:
    """Tune a pure masked FP32 program once per length, using private Metal outputs."""
    def __init__(self, plan):
        from collections import OrderedDict
        spec,self.widths=plan
        names,self.sources,self.block,self.length,_,self.steps,outputs,_=spec
        self.dest,self.index,_=outputs[0]
        self.signature=Signature(Parameter(k,Parameter.POSITIONAL_OR_KEYWORD) for k in names if k!=self.block)
        self.cache=OrderedDict()

    def __getitem__(self,grid):
        def launch(*args,**kwargs):
            from statistics import median
            from time import perf_counter
            from .spatial import _base
            from .row_fusion import shader
            params=self.signature.bind(*args,**kwargs).arguments
            n=params[self.length]
            if type(n) is not int or not 0<n<2**31:
                raise Unsupported("Expected a positive int32 length")
            out=params[self.dest]
            inputs=[params[k] for k in self.sources]
            if any(not isinstance(t,torch.Tensor) or not t.is_mps or t.dtype!=torch.float32
                   or t.layout!=torch.strided or not t.is_contiguous() or t.is_neg() or t.numel()!=n
                   for t in [out,*inputs]):
                raise Unsupported("Tuning requires equal-length contiguous MPS FP32 buffers")
            check_inference("triton/autotune",out)
            if any(t.untyped_storage().data_ptr()==out.untyped_storage().data_ptr() for t in inputs):
                raise Unsupported("Tuning requires a non-aliased output")
            chosen=self.cache.get(n)
            for width in self.widths if chosen is None else (chosen,):
                shape=grid({**params,self.block:width}) if callable(grid) else grid
                if (not isinstance(shape,tuple) or len(shape)!=1 or type(shape[0]) is not int
                        or shape[0]!=cdiv(n,width)):
                    raise Unsupported("Expected a matching covering grid for every candidate")
            fn=shader(out.dtype,self.sources,self.steps,self.index,vector=True)
            if fn is None:
                raise Unsupported("Unsupported arithmetic in tuned Metal program")
            values=[_base(t) for t in inputs]
            def run(target,width):
                fn(target,*values,threads=n,group_size=min(width,n))
            if chosen is None:
                probe=torch.empty_like(out)
                times={w:[] for w in self.widths}
                ref=None
                for w in self.widths:
                    run(probe,w)
                    if ref is None:
                        ref=probe.clone()
                    elif not torch.equal(probe.view(torch.int32),ref.view(torch.int32)):
                        raise Unsupported("Candidate outputs disagree")
                del ref
                torch.mps.synchronize()
                for step in range(3):
                    for w in self.widths[step:]+self.widths[:step]:
                        t=perf_counter()
                        run(probe,w)
                        torch.mps.synchronize()
                        times[w].append(perf_counter()-t)
                chosen=min(times,key=lambda w:median(times[w]))
                self.cache[n]=chosen
                if len(self.cache)>32:
                    self.cache.popitem(last=False)
                record("triton/tune")
            else:
                self.cache.move_to_end(n)
                record("triton/tune_hit")
            target=out if not out.storage_offset() else torch.empty_like(out)
            run(target,chosen)
            if target is not out:
                out.copy_(target)
            record("triton/tuned_metal")
        return launch
