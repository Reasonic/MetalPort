"""Lower pure scalar Torch FX graphs into a split-K Metal attention kernel."""
from functools import partial, lru_cache
from dataclasses import replace
import math
import operator as op

import torch
from torch import fx

from ..infer_paged import dense_decode
from ..runtime import Unsupported, check_inference, record
from .ir import require
from .float_math import expm1
from .score_unary import RULES, helpers


_BINARY={op.add:'+',op.sub:'-',op.mul:'*',op.truediv:'/',op.le:'<=',op.lt:'<',
         op.gt:'>',op.ge:'>=',op.eq:'==',op.ne:'!=',op.and_:'&&',op.or_:'||'}
_UNARY={torch.tanh:'precise::tanh', torch.exp:'precise::exp', torch.sin:'precise::sin',
        torch.cos:'precise::cos',torch.sqrt:'precise::sqrt',torch.rsqrt:'precise::rsqrt',
        torch.log:'precise::log',torch.log2:'precise::log2',torch.exp2:'precise::exp2',
        torch.asinh:'precise::asinh', torch.atan:'precise::atan',torch.log10:'precise::log10',
        torch.abs:'abs',op.abs:'abs',op.neg:'-'}


def _value(arg,env):
    if isinstance(arg,fx.Node):
        entry=env[arg]
        require(type(entry) is tuple,'Index captured tensors explicitly')
        return entry
    if type(arg) is bool:
        return ('true' if arg else 'false','bool')
    if type(arg) is int and abs(arg)<=2**24:
        return (str(arg),'int')
    if type(arg) is float:
        if arg==-math.inf:
            return ('(-INFINITY)','float')
        if math.isfinite(arg) and abs(arg)<3.4e38:
            return (repr(arg)+'f','float')
    raise Unsupported('Unsupported score constant or captured tensor')


_METHODS={fn.__name__:fn for fn in (
    torch.sigmoid, torch.square, torch.relu, torch.log, torch.log2, torch.sqrt,
    torch.rsqrt, torch.tanh, torch.exp, torch.exp2, torch.abs, torch.sin, torch.cos,
    torch.log10, torch.atan, torch.asinh, torch.reciprocal, torch.expm1,
    torch.log1p, torch.minimum, torch.maximum,
    torch.logical_not, torch.logical_and, torch.logical_or, torch.logical_xor,
    torch.bitwise_not, torch.bitwise_and, torch.bitwise_or, torch.bitwise_xor,
    torch.bitwise_left_shift, torch.bitwise_right_shift, torch.remainder,
    torch.floor_divide, torch.fmod)}
_METHODS.update({fn.__name__:fn for fn in RULES})


@lru_cache(maxsize=1)
def _inclusive_clamp():
    # PyTorch changed the boundary derivative. Probe once on CPU without
    # changing the application's gradient or inference state.
    with torch.inference_mode(False), torch.enable_grad():
        x = torch.tensor([-1.0, 1.0], dtype=torch.float32, device="cpu", requires_grad=True)
        grad, = torch.autograd.grad(x.clamp(-1.,1.).sum(),x)
        edges = grad.tolist()
    require(edges in ([0.,0.],[1.,1.]), "Unknown clamp derivative")
    return edges[0] == 1.


def _clipping(node,env):
    """Allow constant bounds. Use the installed PyTorch boundary convention."""
    require(1<=len(node.args)<=3 and set(node.kwargs)<={'min','max'})
    val,dtype=_value(node.args[0],env)
    require(dtype=='float')
    expr=val
    predicates=[]
    for j,(name,fn,cmp) in enumerate((('min','max','>='),('max','min','<=')),1):
        if j<len(node.args):
            require(name not in node.kwargs)
            bound=node.args[j]
        else:
            bound=node.kwargs.get(name)
        if bound is None:continue
        require(type(bound) in (int,float) and math.isfinite(bound))
        literal=_value(bound,env)[0]
        expr=f'{fn}({expr},float({literal}))'
        if not _inclusive_clamp():
            cmp = cmp[0]
        predicates.append(f'({val}{cmp}float({literal}))')
    require(predicates)
    return expr,' && '.join(predicates)


def _log1p(x):
    # Correct the cancellation in log(1+x) for small representable x.
    u = f"(1.f+({x}))"
    return (f"({u}==1.f ? ({x}) : (abs({x})<0.5f ? "
            f"precise::log({u})*(({x})/({u}-1.f)) : precise::log({u})))")


_INDEX_OPS = {
    torch.bitwise_and: op.and_, torch.bitwise_or: op.or_, torch.bitwise_xor: op.xor,
    torch.bitwise_not: op.invert, torch.bitwise_left_shift: op.lshift,
    torch.bitwise_right_shift: op.rshift, torch.remainder: op.mod,
    torch.floor_divide: op.floordiv,
}
_BITS = {op.and_: '&', op.or_: '|', op.xor: '^'}
_LOGIC = {torch.logical_and: '&&', torch.logical_or: '||', torch.logical_xor: '!='}


def _expression(node,args,fn=None):
    f=fn or node.target
    f=_INDEX_OPS.get(f,f)
    (a,ta),*rest=args
    if ta=='int' and not rest and f in (op.neg,op.abs,torch.abs):
        return (f'int(0u-uint({a}))' if f==op.neg else f'int(abs({a}))'),'int'
    if not rest and ta=='float':
        functional = torch.nn.functional
        if f in RULES:
            return RULES[f][0].format(x=f'({a})'), 'float'
        if f is torch.expm1:
            return expm1(a), 'float'
        if f is torch.reciprocal:
            return f'1.f/({a})', 'float'
        if f is functional.softsign:
            return f'({a})/(1.f+abs({a}))', 'float'
        if f is torch.log1p:
            return _log1p(a), 'float'
        if f is functional.silu:
            return f"({a})/(1.f+precise::exp(-({a})))", 'float'
        if f in (functional.softplus, functional.mish, functional.logsigmoid):
            tail = _log1p(f"precise::exp(-abs({a}))")
            if f is functional.logsigmoid:
                return f"min(0.f,{a})-{tail}", 'float'
            softplus = f"max(0.f,{a})+{tail}"
            if f is functional.mish:
                return f"({a})*precise::tanh({softplus})", 'float'
            return f"({a}>20.f ? {a} : {softplus})", 'float'
        if f==torch.sigmoid:return f'(1.f/(1.f+precise::exp(-({a}))))','float'
        if f==torch.square:return f'({a})*({a})','float'
        if f==torch.relu:return f'max(0.f,{a})','float'
    if f in _UNARY and not rest and ta!='bool':
        # A single rounding in rsqrt changes exact amax ties compared
        # with PyTorch CPU's separately rounded sqrt and reciprocal.
        if f is torch.rsqrt:
            return f'(1.f/precise::sqrt(float({a})))','float'
        return f'{_UNARY[f]}(float({a}))','float'
    if f is op.invert and not rest and ta == 'int':
        return f'~({a})', 'int'
    if not rest and ((f is op.invert and ta == 'bool') or
                     (f is torch.logical_not and ta in ('int','bool'))):
        return f'!bool({a})', 'bool'
    if f==torch.where and len(rest)==2 and ta=='bool':
        (b,tb),(c,tc)=rest
        if tb == tc == 'bool':
            return f'{a} ? {b} : {c}', 'bool'
        require('bool' not in (tb,tc))
        return f'{a} ? float({b}) : float({c})','float'
    require(len(rest)==1,'Unsupported score opcode '+str(f))
    (b,tb),=rest
    if f in (torch.maximum, torch.minimum):
        require(ta == tb and ta in ('float','int'))
        fn = "max" if f is torch.maximum else "min"
        return f"{fn}({a},{b})", ta
    if f in _LOGIC:
        require(ta in ('int','bool') and tb in ('int','bool'))
        return f'bool({a}) {_LOGIC[f]} bool({b})', 'bool'
    if f in _BITS:
        require(ta == tb and ta in ('int','bool'))
        symbol = _BITS[f] if ta == 'int' else ('!=' if f is op.xor else _BINARY[f])
        return f'{a} {symbol} {b}', ta
    require('bool' not in (ta,tb))
    if ta == tb == 'int':
        if f in (op.lshift, op.rshift):
            require(type(node.args[1]) is int and 0 <= node.args[1] < 32,
                    'Expected a constant int32 shift in [0,32)')
            if f is op.lshift:
                return f'int(uint({a}) << {b})', 'int'
            return f'({a}) >> {b}', 'int'
        if f in (op.mod, op.floordiv, torch.fmod):
            require(type(node.args[1]) is int and node.args[1] > 0,
                    'Expected a positive constant divisor')
            # Metal truncates toward zero. Python // and % round toward -inf.
            if f is torch.fmod:
                return f'({a})%{b}', 'int'
            if f is op.mod:
                return f'((({a})%{b})+{b})%{b}', 'int'
            return f'(({a})/{b}-int((({a})%{b})<0))', 'int'
    require(f in _BINARY, 'Unsupported score operation')
    if f in (op.eq,op.ne,op.lt,op.gt,op.le,op.ge):
        return f'{a} {_BINARY[f]} {b}','bool'
    if ta==tb=='int':
        require(f in (op.add,op.sub,op.mul),'Use float division in score modifiers')
        # FX index operations have int32 wraparound semantics.
        return f'int(uint({a}) {_BINARY[f]} uint({b}))','int'
    return f'float({a}) {_BINARY[f]} float({b})','float'


class _ModuleTracer(fx.Tracer):
    def is_leaf_module(self, module, qualified_name):
        # Trace standard activation modules into their functional form. Their
        # keyword arguments pass through the same checks as direct calls.
        if type(module) in (
            torch.nn.GELU, torch.nn.SELU, torch.nn.CELU, torch.nn.Hardtanh,
            torch.nn.Hardswish, torch.nn.Hardsigmoid, torch.nn.Threshold,
            torch.nn.Softshrink, torch.nn.Hardshrink, torch.nn.ReLU6,
            torch.nn.Softplus,
        ):
            return False
        return super().is_leaf_module(module, qualified_name)


class _ScoreTracer(_ModuleTracer):
    """Keep closure parameters attached to the synthetic FX root by identity."""

    def create_arg(self, value):
        if isinstance(value, torch.nn.Parameter) and not any(
            value is saved for saved in self.root.parameters()
        ):
            self.root.register_parameter(f"_mp_table_{len(self.root._parameters)}", value)
        return super().create_arg(value)


def _trace(fn):
    tracer = _ModuleTracer() if isinstance(fn, torch.nn.Module) else _ScoreTracer()
    graph = tracer.trace(fn)
    return fx.GraphModule(tracer.root, graph)


def _emit(fn,mask,code,bindings,dual=None,boundaries=None,curves=None):
    slopes={}
    directions={}

    def curve(node, temp, expr, direction):
        if expr is None:
            curves[None] = False
            return
        directions[node] = 'u'+temp
        curves[node] = 'dd' + temp
        dual.extend(['#if MP_SECOND', f'    float u{temp} = {direction};', f'    float dd{temp} = {expr};', '#endif'])

    if dual is not None and fn is None:
        dual.extend(["#if MP_SECOND", "    return float4(s,1.f,mp_u,0.f);", "#else", "    return float4(s,1.f,0.f,0.f);", "#endif"])
    if fn is None:
        return 'true' if mask else 's'
    try:
        module=_trace(fn)
        graph=module.graph
        if not mask:
            from .score_decompose import decompose
            decompose(graph)
    except Exception as exc:
        raise Unsupported('Cannot trace this scalar attention modifier') from exc
    names=list('bhqk' if mask else 'sbhqk')
    env={}
    for node in graph.nodes:
        require(len(env)<128,'Unsupported score graph')
        # Scalar boolean constructors and same-device moves in composed masks.
        # Disallow arbitrary Tensor.to casts and device transfers.
        if node.op=='call_function' and node.target in (torch.nn.functional.leaky_relu, torch.nn.functional.elu):
            leaky=node.target is torch.nn.functional.leaky_relu
            key='negative_slope' if leaky else 'alpha'
            require(len(node.args)==1 and set(node.kwargs)<={key,'inplace'}
                    and node.kwargs.get('inplace',False) is False,'Expected an out-of-place score modifier')
            param=node.kwargs.get(key,0.01 if leaky else 1.)
            require(type(param) in (float,int) and math.isfinite(param))
            alpha='float('+_value(param,env)[0]+')'
            x,kind=_value(node.args[0],env)
            require(kind=='float')
            if boundaries is not None:boundaries.add(node)
            temp='v'+str(len(code))
            negative=x if leaky else expm1(x)
            code.append(f'    float {temp} = ({x}>0.f ? {x} : {alpha}*({negative}));')
            env[node]=(temp,'float')
            if dual is not None:
                dual.append(code[-1])
                if node.args[0] in slopes:
                    deriv=alpha if leaky else f'{alpha}*precise::exp({x})'
                    dual.append(f'    float d{temp} = ({x}>0.f ? 1.f : {deriv})*{slopes[node.args[0]]};')
                    slopes[node]='d'+temp
                    d=slopes[node.args[0]]
                    dd=curves.get(node.args[0],'0.f')
                    u=directions.get(node.args[0],'0.f')
                    tail=dd if leaky else f'({dd}+{d}*{u})'
                    curve(node,temp,f'({x}>0.f ? {dd} : {deriv}*{tail})',f'({x}>0.f ? 1.f : {deriv})*{u}')
            continue
        if mask and node.op=='call_method' and node.target in ('new_ones','new_zeros'):
            require(len(node.args)==2 and node.args[1]==() and node.kwargs=={'dtype':torch.bool})
            env[node]=('true' if node.target=='new_ones' else 'false','bool')
            continue
        if ((node.op=='call_function' and node.target is torch.clamp)
                or (node.op=='call_method' and node.target=='clamp')):
            expr,predicate=_clipping(node,env)
            if boundaries is not None:boundaries.add(node)
            temp='v'+str(len(code))
            code.append(f'    float {temp} = {expr};')
            env[node]=(temp,'float')
            if dual is not None:
                dual.append(code[-1])
                if node.args[0] in slopes:
                    dual.append(f'    float d{temp} = ({predicate}) ? {slopes[node.args[0]]} : 0.f;')
                    slopes[node]='d'+temp
                    curve(node,temp,f"({predicate}) ? {curves.get(node.args[0],'0.f')} : 0.f",
                          f"({predicate}) ? {directions.get(node.args[0],'0.f')} : 0.f")
            continue
        if node.kwargs:
            require(node.op == 'call_function' and node.target in (
                torch.nn.functional.silu, torch.nn.functional.mish)
                and set(node.kwargs) == {'inplace'} and node.kwargs['inplace'] is False,
                'Unsupported score graph')
        if mask and node.op=='call_function' and node.target is getattr:
            require(len(node.args)==2 and node.args[1]=='device' and _value(node.args[0],env)[1]=='bool')
            env[node]=('','device')
            continue
        if mask and node.op=='call_method' and node.target=='to':
            require(len(node.args)==2 and _value(node.args[1],env)[1]=='device')
            value=env[node.args[0]]
            if type(value) is torch.Tensor:
                require(value.dtype==torch.bool and value.ndim==0 and node.args[0].op=='get_attr'
                        and node.args[0].target.startswith('_tensor_constant'))
                value=('true' if value.item() else 'false','bool')
            require(value[1]=='bool')
            env[node]=value
            continue
        if node.op=='placeholder':
            require(names,'Unexpected modifier arguments')
            name=names.pop(0)
            env[node]=(name,'float' if name=='s' else 'int')
            if name=='s':
                slopes[node]='float(MP_CAPTURE < 0)'
                directions[node]='mp_u'
        elif node.op=='get_attr':
            owner,_,attr=node.target.rpartition('.')
            env[node]=getattr(module.get_submodule(owner),attr)
        elif (node.op=='call_method' and node.target=='__getitem__') or (
                node.op=='call_function' and node.target==op.getitem):
            from .masks import capture
            text,dtype,slot,offset=capture(node,env,bindings,allow_grad=not mask)
            temp='v'+str(len(code))
            code.append(f'    {dtype} {temp} = {text};')
            env[node]=(temp,dtype)
            if dual is not None:
                dual.append(code[-1])
                if bindings[slot].trainable:
                    slopes[node]=f'float(MP_CAPTURE == {slot})'
                    start=sum(b.tensor.numel() for b in bindings[:slot] if b.trainable)
                    directions[node]=f'mp_seeds[{start}+({offset})]'
                    if bindings[slot].needs_scatter:
                        dual.append(f'    if (MP_CAPTURE == {slot}) mp_address={offset};')
        elif node.op=='call_function' or (node.op=='call_method' and node.target in _METHODS):
            target=node.target if node.op=='call_function' else _METHODS[node.target]
            require(node.args,'Empty modifier call')
            args=[_value(arg,env) for arg in node.args]
            text,dtype=_expression(node,args,target)
            if boundaries is not None and (target in (torch.relu, torch.minimum, torch.maximum) or
                    (dtype=='bool' and any(arg in slopes for arg in node.args))):
                boundaries.add(node)
            temp='v'+str(len(code))
            code.append(f'    {dtype} {temp} = {text};')
            env[node]=(temp,dtype)
            if dual is not None:
                dual.append(code[-1])
                if dtype=='float' and any(arg in slopes for arg in node.args):
                    from .attention_grad import curvature, tangent
                    terms=[slopes.get(arg,'0.f') for arg in node.args]
                    expr=tangent(target,args,terms,temp)
                    dual.append(f'    float d{temp} = {expr};')
                    slopes[node]='d'+temp
                    second=[curves.get(arg,'0.f') for arg in node.args]
                    seeds=[directions.get(arg,'0.f') for arg in node.args]
                    cross=curvature(target,args,terms,second,temp,slopes[node],seeds,'u'+temp)
                    curve(node,temp,cross,tangent(target,args,seeds,temp))
        elif node.op=='output':
            result,dtype=_value(node.args[0],env)
            require(not names and dtype==('bool' if mask else 'float'),'Wrong modifier signature or result')
            if dual is not None:
                slope=slopes.get(node.args[0],'0.f')
                dd=curves.get(node.args[0],'0.f')
                direction=directions.get(node.args[0],'0.f')
                dual.extend(['#if MP_SECOND', f'    return float4({result},{slope},{direction},{dd});',
                             '#else', f'    return float4({result},{slope},0.f,0.f);', '#endif'])
            return result
        else:
            raise Unsupported('Unsupported score graph node '+node.op)
    raise Unsupported('Missing modifier result')


def compile_attention(score_mod=None,mask_mod=None,*,erf_mode="precise"):
    """Compile score and visibility functions for MPS.

    The returned callable accepts score_backend="streaming" (default),
    "native" (bounded FP32 score map and native MPS reductions) or
    "compensated" (also compensate every query-key dot product).
    With erf_mode="torch_arm", approximate large-magnitude erf scores
    in ARM PyTorch's vector arithmetic order for FP32 peak gradients.
    This also applies to erf inside decomposed GELU.
    """
    require(type(erf_mode) is str and erf_mode in ("precise", "torch_arm"),
            "Expected erf_mode='precise' or 'torch_arm'")
    return _compile(score_mod,mask_mod,erf_mode=erf_mode)


def _compile(score_mod, mask_mod, *, block_lookup=None, post_bias=False, erf_mode="precise"):
    """Trace trusted, pure score(s,b,h,q,k) and mask(b,h,q,k) functions once."""
    bindings=[]
    code=['inline bool mp_visible(int b,int h,int q,int k MP_DECL) {']
    if block_lookup:
        code.extend([f'    uchar block_state={block_lookup};',
                     '    if(block_state!=1) return block_state==2;'])
    visible=_emit(mask_mod,True,code,bindings)
    code.extend([f'    return {visible};','}',
                 'inline float mp_modify(float s,int b,int h,int q,int k MP_DECL) {'])
    dual=['inline float4 mp_dual(float s,int b,int h,int q,int k,thread int &mp_address MP_JET_DECL MP_DECL) {']
    boundaries=set()
    curves={}
    score=_emit(score_mod,False,code,bindings,dual,boundaries,curves)
    dual.append('}')
    if None not in curves:
        dual.insert(0,'#define MP_HAS_CURVATURE 1')
    code.extend([f'    return {score};','}'])
    slots=[(item.word,f'mp_data{i}') for i,item in enumerate(bindings)]
    if block_lookup:
        slots.append(('uchar','mp_blocks'))
    from .masks import needs_guard,CHECK_INDEX
    guarded=needs_guard(bindings)
    require(len(slots)+int(guarded)<=6,'Too many attention buffers')
    macros=['#define MP_DECL '+''.join(f', device const {t} *{n}' for t,n in slots),
            '#define MP_PASS '+''.join(f', {n}' for _,n in slots)]
    if boundaries and not post_bias:
        from .stable_score import SOURCE
        macros.append(SOURCE)
    if post_bias:
        require(score_mod is not None)
        macros.append('#define MP_POST_BIAS 1')
    if guarded:
        macros[0]+=', device atomic_uint *mp_fault'
        macros[1]+=', mp_fault'
        macros.append(CHECK_INDEX)
    plain=score_mod is None and mask_mod is None and block_lookup is None
    return partial(_run,'\n'.join(macros+helpers(code,erf_mode=erf_mode)+code),tuple(bindings),plain,"\n".join(dual))


def _native_scores(q, k, v, scale, mask, stable):
    """Materialize FP32 scores, compensating dots at hard score boundaries."""
    b, h, m, d = q.shape
    n = k.size(2)
    groups = k.size(1)
    require(q.dtype == torch.float32 and groups > 0 and h % groups == 0
            and k.shape == (b,groups,n,d)
            and v.shape[:3] == (b,groups,n) and min(b,h,m,n,d,v.size(3)) > 0
            and max(m,n) <= 32768 and max(d,v.size(3)) <= 1024
            and max(q.numel(), k.numel(), v.numel(), b*h*m*v.size(3)) < 2**31
            and b*h*m*n <= 2**24,
            "Native scores require bounded FP32 attention with compatible heads")
    scale = d**-0.5 if scale is None else scale
    require(type(scale) in (int,float) and math.isfinite(scale), "Invalid attention scale")
    if mask is not None:
        require(mask.device == q.device and mask.dtype in (torch.bool, torch.float32)
                and mask.layout == torch.strided and not mask.is_nested
                and 2 <= mask.ndim <= 4
                and all(size in (1, axis) for size,axis in zip(reversed(mask.shape), (n,m,h,b))),
                "Invalid native score mask")
    # Fold query heads into rows within each group instead of repeating KV.
    rows = q if h == groups else q.reshape(b,groups,-1,d)
    record("compiler/native_scores")
    if stable:
        from .materialized import stable_dot
        return stable_dot(rows,k,mask,scale,(b,h,m,n))
    scores = (rows @ k.mT).reshape(b,h,m,n) * scale
    if mask is not None:
        scores = scores.masked_fill(~mask, -torch.inf) if mask.dtype == torch.bool else scores + mask
    return scores


def _run(modifier,bindings,plain,dual,q,k,v,*,scale=None,mask=None,block_data=None,aux=False,suffix_padding=False,score_backend="streaming"):
    from .masks import bind,needs_guard
    require(all(type(t) is torch.Tensor and t.is_mps and t.ndim==4 and t.layout==torch.strided
                and t.device==q.device and t.dtype==q.dtype and not t.is_nested
                for t in (q,k,v)) and q.dtype in (torch.float16,torch.bfloat16,torch.float32)
            and not torch.is_autocast_enabled('mps'),'Expected MPS attention tensors')
    require(mask is None or type(mask) is torch.Tensor)
    require(type(score_backend) is str and score_backend in ("streaming","native","compensated"),
            "Unknown attention score backend")
    if score_backend != "streaming":
        from .materialized import attention
        if not torch.is_grad_enabled():
            check_inference("compiled attention", q)
        require(dual is not None and type(aux) is bool and not suffix_padding
                and block_data is None and "mp_blocks" not in modifier
                and "#define MP_POST_BIAS" not in modifier,
                "Native scores require a dense pre-modifier mask")
        if aux and ("precise::sin(" in modifier or "precise::cos(" in modifier):
            from .stable_score import stable_trig
            modifier,dual=stable_trig(modifier,dual)
        stable = score_backend == "compensated" or "#define MP_STABLE_EDGE" in modifier
        scores = _native_scores(q,k,v,scale,mask,stable)
        return attention(modifier,dual,bindings,scores,v,aux)
    if mask is not None:
        # The shader advances one element per key. Preserve the other
        # broadcasts and let autograd reduce a singleton key axis.
        while mask.ndim < 2:
            mask = mask.unsqueeze(0)
        if mask.size(-1) == 1 and k.size(2) != 1:
            require(mask.numel() * k.size(2) <= 2**24, "Expanded mask exceeds scratch limit")
            mask = mask.expand(*mask.shape[:-1], k.size(2))
    require((block_data is not None)==("mp_blocks" in modifier), 'Unexpected block metadata')
    require(type(aux) is bool or dual is None and aux==2,'Invalid auxiliary output option')
    trainable=any(item.trainable for item in bindings)
    if torch.is_grad_enabled() and (trainable or any(t is not None and t.requires_grad for t in (q,k,v,mask))):
        from .attention_grad import Attention
        require(dual is not None and not suffix_padding,'Unsupported gradient options')
        require(all(0<t.numel()<2**31 and not t.is_neg() for t in (q,k,v))
                and math.prod(k.shape[:3])<2**26 and math.prod(q.shape[:3])<2**26
                and q.size(-1)<=1024 and v.size(-1)<=1024 and q.size(2)<=32768 and k.size(2)<=32768,
                'Unsupported backward shape')
        if mask is not None:
            require(mask.device==q.device and mask.layout==torch.strided and not mask.is_nested
                    and not mask.is_neg() and mask.numel()<2**31)
            require(not mask.requires_grad or q.size(0)*q.size(1)*q.size(2)*k.size(2)<=2**24,
                    'Trainable attention bias exceeds scratch limit')
        if trainable:
            require(q.size(0)*q.size(1)*q.size(2)*k.size(2)<=2**24,
                    'Trainable score table exceeds scratch limit')
        if aux and ("precise::sin(" in modifier or "precise::cos(" in modifier):
            from .stable_score import stable_trig
            modifier,dual=stable_trig(modifier,dual)
        # Returning a differentiable maximum introduces a hard decision
        # boundary even when the score modifier itself is smooth.
        if aux and "#define MP_STABLE_EDGE" not in modifier and "#define MP_POST_BIAS" not in modifier:
            from .stable_score import SOURCE
            modifier=SOURCE+modifier
        plan=(modifier,bindings,plain,dual,scale,aux)
        return Attention.apply(q,k,v,mask,block_data,plan,*(b.tensor for b in bindings))
    if torch.is_grad_enabled():
        with torch.no_grad():
            return _run(modifier,bindings,plain,None,q,k,v,scale=scale,mask=mask,block_data=block_data,
                        aux=aux,suffix_padding=suffix_padding)
    check_inference('compiled attention',q)
    if k.stride(-1)!=1 or v.stride(-1)!=1:
        require(k.numel()<2**30 and v.numel()<2**30,'Excessive cache packing')
        k=k.contiguous() if k.stride(-1)!=1 else k
        v=v.contiguous() if v.stride(-1)!=1 else v
        record('compiler/packed_features')
    buffers=bind(bindings,q,k)
    if block_data is not None:
        buffers.append(block_data)
    fault=None
    if needs_guard(bindings):
        fault=torch.zeros(1,dtype=torch.int32,device=q.device)
        buffers.append(fault)
    # A plain single-token decode can reuse the shared-head kernel. Keep
    # arbitrary score programs, auxiliary stats and BF16 on their own path.
    if suffix_padding:
        require(not aux and not buffers and mask is not None and mask.dtype==torch.bool
                and mask.shape==(q.size(0),1,1,k.size(2)) and q.size(2)<=k.size(2)<=128)
        modifier='#define MP_PAD_ROWS 1\n'+modifier
    elif (plain and not buffers and not aux and q.dtype!=torch.bfloat16
            and max(q.size(-1),v.size(-1))<=256 and q.size(2)==1 and k.size(2)>=1024 and q.size(1)>k.size(1)):
        modifier=None
    result=dense_decode(q,k,v,mask,scale,modifier=modifier,buffers=tuple(buffers),aux=aux)
    require(result is not None,'Unsupported attention geometry, layout or mask')
    if fault is not None:
        require(not fault.item(),'Computed capture index out of bounds')
        record('compiler/indexed_attention')
    record('compiler/fx_attention')
    return result


def create_block_mask(mask_mod,B,H,Q_LEN,KV_LEN,device='cuda',BLOCK_SIZE=128,_compile=False):
    from torch.nn.attention.flex_attention import create_block_mask as create
    require(not _compile,'Compile mask modifiers using the Metal backend')
    target='mps' if str(device) in ('cuda','cuda:0') else device
    return create(mask_mod,B,H,Q_LEN,KV_LEN,device=target,BLOCK_SIZE=BLOCK_SIZE)


def flex_attention(query,key,value,score_mod=None,block_mask=None,scale=None,enable_gqa=False,
                   return_lse=False,kernel_options=None,*,return_aux=None):
    """Checked FlexAttention with first and selected second derivatives on MPS."""
    from torch.nn.attention.flex_attention import AuxOutput,AuxRequest
    from .masks import blocks
    require(kernel_options is None and not (return_lse and return_aux is not None)
            and (return_aux is None or isinstance(return_aux,AuxRequest)),'Unsupported FlexAttention options')
    require(enable_gqa or query.size(1)==key.size(1),'Set enable_gqa for grouped query')
    data=lookup=mask_mod=None
    if block_mask is not None:
        data,lookup=blocks(block_mask,query,key)
        mask_mod=block_mask.mask_mod
        record('compiler/block_mask')
    aux=return_lse or return_aux is not None
    from . import attention_math
    if attention_math.enabled():
        from ..placement import placed_call
        result=placed_call(partial(attention_math.attention,query,key,value,scale=scale,
                           score_mod=score_mod,blocks=(block_mask,data) if data is not None else None,
                           stats=aux))
        if not aux:
            return result
        out,lse,maximum=result
        if return_lse:
            return out,lse
        return out,AuxOutput(lse=lse if return_aux.lse else None,
                             max_scores=maximum if return_aux.max_scores else None)
    op=_compile(score_mod,mask_mod,block_lookup=lookup)
    result=op(query,key,value,scale=scale,block_data=data,aux=aux)
    if not aux:
        return result
    out,stats=result
    if return_lse:
        return out,stats[...,0].contiguous()
    return out,AuxOutput(lse=stats[...,0].contiguous() if return_aux.lse else None,
                         max_scores=stats[...,1].contiguous() if return_aux.max_scores else None)


def _cache_modifier(shift,causal,window,cap,slopes):
    left,right=window
    if causal:
        right=0

    def visible(b,h,i,j):
        diff=j-(i+shift)
        if left>=0 and right>=0:
            return (diff>=-left)&(diff<=right)
        if left>=0:
            return diff>=-left
        if right>=0:
            return diff<=right
        return True

    def score(s,b,h,i,j):
        if cap:
            s=float(cap)*torch.tanh(s/float(cap))
        if slopes is not None:
            s=s-slopes[h]*abs(j-(i+shift))
        return s

    return compile_attention(score,visible)


def training_attention(q, k, v, scale, causal, window, cap, slopes):
    """Differentiate dense or segmented BTHD attention in the checked FX subset."""
    require(type(causal) is bool and not torch.is_autocast_enabled("mps")
            and (slopes is None or not slopes.requires_grad),
            "Expected fixed slopes and explicit attention dtypes")
    if slopes is not None and slopes.ndim == 2:
        return torch.cat([training_attention(q[i:i+1], k[i:i+1], v[i:i+1], scale,
                                             causal, window, cap, slope)
                          for i, slope in enumerate(slopes)])
    op = _cache_modifier(k.size(1)-q.size(1), causal, window, cap, slopes)
    out = op(q.transpose(1,2), k.transpose(1,2), v.transpose(1,2), scale=scale)
    record("compiler/flash_training")
    return out.transpose(1,2).contiguous()


def cache_attention(q,k,v,scale,causal,window,cap,slopes):
    """Compile suffix-aligned visibility and bias after staging a logical KV row."""
    op=_cache_modifier(k.size(1)-q.size(1),causal,window,cap,slopes)
    out,stats=op(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),scale=scale,aux=True)
    return out.transpose(1,2).contiguous(),stats[...,0].contiguous()


@lru_cache(maxsize=32)
def _physical_plan(causal,window,cap,heads):
    # No user storage is retained. Bind the actual slope tensor per launch.
    # The read kernel supplies suffix-aligned query indices at runtime.
    template=torch.empty(heads,device='cpu',dtype=torch.float32) if heads else None
    return _cache_modifier(0,causal,window,cap,template).args[:2]


def physical_cache(q,kc,vc,row,old,k,v,scale,causal,window,cap,slopes,*,leftpad=0):
    """Read one validated logical sequence from physical pages plus a pending append."""
    from ..infer_paged import _contig,_library,_split
    from ..spatial import _base
    from .masks import bind
    strided=not (_contig(kc) and _contig(vc))
    if strided:
        from ..cache_pages import writable
        if not writable(kc) or not writable(vc):
            return None
    check_inference('physical cache attention',q)
    require(not torch.is_autocast_enabled('mps') and not q.requires_grad and not q.is_neg()
            and not kc.requires_grad and not vc.requires_grad,'Expected inference cache')
    _,m,h,d=q.shape
    groups=kc.size(2)
    width=kc.size(1)
    require(type(leftpad) is int and 0 <= leftpad <= old < 2**31)
    n=old-leftpad+(len(k) if k is not None else 0)
    require(1<=m<=32768 and 1<=n<=32768 and 1<=d<=1024 and m*h*max(128,d)<2**31)
    require(width>0 and old>=0 and q.size(0)==1 and q.is_mps and h>0 and groups>0 and h%groups==0 and kc.shape==vc.shape
            and kc.size(3)==d and q.dtype==kc.dtype==vc.dtype and q.device==kc.device==vc.device)
    pages=([row] if type(row) is int else row)[:(old+width-1)//width]
    require(len(pages)==(old+width-1)//width and all(type(p) is int and 0<=p<len(kc) for p in pages))
    if k is not None and len(k):
        require(k.shape==v.shape==(n-old+leftpad,groups,d) and not k.requires_grad and not v.requires_grad
                and k.device==v.device==q.device and k.dtype==v.dtype==q.dtype
                and not k.is_neg() and not v.is_neg() and k.numel()<2**31)
        pending=(_base(k),_base(v))
    scale=d**-.5 if scale is None else scale
    require(abs(scale)<=3.4e38)
    modifier,slots=_physical_plan(bool(causal),tuple(window),float(cap),h if slopes is not None else 0)
    bindings=tuple(replace(item,tensor=slopes) for item in slots)
    query=_base(q.transpose(1,2))
    extra=bind(bindings,query,kc)
    parts=(n+127)//128
    strides=[]
    if strided:
        # Prefix reads use independent element strides. The pending K/V rows
        # are compact, so no full cache materialization is required.
        strides=[stride if dim>1 else 0 for t in (kc,vc)
                 for dim,stride in zip(t.shape,t.stride())]
        modifier='#define MP_STRIDED_CACHE 1\n'+modifier
    mapping=torch.tensor([old-leftpad,width,*strides,leftpad,*pages],device=q.device,dtype=torch.int32)
    lib=_library(q.dtype,0,True,True,parts>32,None,'#define MP_CACHE 1\n'+modifier,True)
    out=torch.empty_like(query)
    stats=torch.empty((1,h,m,2),device=q.device,dtype=torch.float32)
    def storage(t):
        end=1+t.storage_offset()+sum((dim-1)*s for dim,s in zip(t.shape,t.stride()))
        require(0<end<2**31,'Physical cache span exceeds index limit')
        return t.as_strided((end,),(1,),0)
    keys,values=storage(kc),storage(vc)
    if k is None or not len(k):
        pending=(keys,values)
    args=(kc.storage_offset(),vc.storage_offset(),1,h,groups,d,n,0,n,float(scale),0.,m,
          0,0,0,d,0,mapping,*pending,*extra)
    _split(lib,(query,keys,values),args,(out,stats,d,n),m*h,parts,d)
    if strided:
        record('compiler/strided_physical_cache')
    record('compiler/physical_cache')
    record('compiler/fx_attention')
    return out.transpose(1,2).contiguous(),stats[...,0].contiguous()
