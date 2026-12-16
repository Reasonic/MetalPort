"""Lower pure scalar Torch FX graphs into a split-K Metal attention kernel."""
from functools import partial
import math
import operator as op

import torch
from torch import fx

from ..infer_paged import dense_decode
from ..runtime import Unsupported, check_inference, record
from .ir import require


_BINARY={op.add:'+',op.sub:'-',op.mul:'*',op.truediv:'/',op.le:'<=',op.lt:'<',
         op.gt:'>',op.ge:'>=',op.eq:'==',op.ne:'!=',op.and_:'&&',op.or_:'||'}
_UNARY={torch.tanh:'precise::tanh', torch.exp:'precise::exp', torch.sin:'precise::sin',
        torch.cos:'precise::cos',torch.abs:'abs',op.abs:'abs',op.neg:'-'}


def _value(arg,env):
    if isinstance(arg,fx.Node):
        return env[arg]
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


def _expression(node,args):
    f=node.target
    (a,ta),*rest=args
    if f in _UNARY and not rest and ta!='bool':
        return f'{_UNARY[f]}(float({a}))','float'
    if f==op.invert and not rest and ta=='bool':
        return f'!({a})','bool'
    if f==torch.where and len(rest)==2 and ta=='bool':
        (b,tb),(c,tc)=rest
        require('bool' not in (tb,tc))
        return f'{a} ? float({b}) : float({c})','float'
    require(len(rest)==1,'Unsupported score opcode '+str(f))
    (b,tb),=rest
    if f in (op.and_,op.or_):
        require(ta==tb=='bool')
        return f'{a} {_BINARY[f]} {b}','bool'
    require('bool' not in (ta,tb))
    if f==op.mod and ta==tb=='int' and type(node.args[1]) is int and node.args[1]>0:
        return f'(({a}%{b})+{b})%{b}','int'
    require(f in _BINARY, 'Unsupported score operation')
    if f in (op.eq,op.ne,op.lt,op.gt,op.le,op.ge):
        return f'{a} {_BINARY[f]} {b}','bool'
    if ta==tb=='int':
        require(f in (op.add,op.sub,op.mul),'Use float division in score modifiers')
        # FX index operations have int32 wraparound semantics.
        return f'int(uint({a}) {_BINARY[f]} uint({b}))','int'
    return f'float({a}) {_BINARY[f]} float({b})','float'


def _emit(fn,mask,code):
    if fn is None:
        return 'true' if mask else 's'
    try:
        graph=fx.symbolic_trace(fn).graph
    except Exception as exc:
        raise Unsupported('Cannot trace this scalar attention modifier') from exc
    names=list('bhqk' if mask else 'sbhqk')
    env={}
    for node in graph.nodes:
        require(len(env)<128 and not node.kwargs,'Unsupported score graph')
        if node.op=='placeholder':
            require(names,'Unexpected modifier arguments')
            name=names.pop(0)
            env[node]=(name,'float' if name=='s' else 'int')
        elif node.op=='call_function':
            require(node.args,'Empty modifier call')
            text,dtype=_expression(node,[_value(arg,env) for arg in node.args])
            temp='v'+str(len(code))
            code.append(f'    {dtype} {temp} = {text};')
            env[node]=(temp,dtype)
        elif node.op=='output':
            result,dtype=_value(node.args[0],env)
            require(not names and dtype==('bool' if mask else 'float'),'Wrong modifier signature or result')
            return result
        else:
            raise Unsupported('Unsupported score graph node '+node.op)
    raise Unsupported('Missing modifier result')


def compile_attention(score_mod=None, mask_mod=None):
    """Trace trusted, pure score(s,b,h,q,k) and mask(b,h,q,k) functions once."""
    code=['inline float mp_modify(float s,int b,int h,int q,int k) {']
    visible=_emit(mask_mod,True,code)
    code.append(f'    if (!({visible})) return -INFINITY;')
    score=_emit(score_mod,False,code)
    code.append(f'    return {score};\n}}')
    return partial(_run,'\n'.join(code))


def _run(modifier,q,k,v,*,scale=None,mask=None):
    require(all(type(t) is torch.Tensor and t.is_mps and t.ndim==4 and t.layout==torch.strided
                and t.device==q.device and t.dtype==q.dtype and not t.requires_grad and not t.is_nested
                for t in (q,k,v)) and q.dtype in (torch.float16,torch.bfloat16,torch.float32)
            and not torch.is_autocast_enabled('mps'),'Expected MPS inference tensors')
    require(mask is None or type(mask) is torch.Tensor and not mask.requires_grad)
    check_inference('compiled attention',q)
    result=dense_decode(q,k,v,mask,scale,modifier=modifier)
    require(result is not None,'Unsupported attention geometry, layout or mask')
    record('compiler/fx_attention')
    return result


def flex_attention(query,key,value,score_mod=None,block_mask=None,scale=None,enable_gqa=False,
                   return_lse=False,kernel_options=None):
    """Inference subset of torch.nn.attention.flex_attention."""
    require(block_mask is None and not return_lse and kernel_options is None,
            'BlockMask, LSE and custom options are unsupported')
    require(enable_gqa or query.size(1)==key.size(1),'Set enable_gqa for grouped query')
    return compile_attention(score_mod)(query,key,value,scale=scale)
