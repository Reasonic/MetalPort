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


def _emit(fn,mask,code,bindings):
    if fn is None:
        return 'true' if mask else 's'
    try:
        module=fx.symbolic_trace(fn)
        graph=module.graph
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
        elif node.op=='get_attr':
            env[node]=getattr(module,node.target)
        elif node.op=='call_method' and node.target=='__getitem__':
            from .masks import capture
            env[node]=capture(node,env,bindings)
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


def compile_attention(score_mod=None,mask_mod=None):
    return _compile(score_mod,mask_mod)


def _compile(score_mod, mask_mod, *, block_lookup=None):
    """Trace trusted, pure score(s,b,h,q,k) and mask(b,h,q,k) functions once."""
    bindings=[]
    code=['inline bool mp_visible(int b,int h,int q,int k MP_DECL) {']
    if block_lookup:
        code.extend([f'    uchar block_state={block_lookup};',
                     '    if(block_state!=1) return block_state==2;'])
    visible=_emit(mask_mod,True,code,bindings)
    code.extend([f'    return {visible};','}',
                 'inline float mp_modify(float s,int b,int h,int q,int k MP_DECL) {'])
    score=_emit(score_mod,False,code,bindings)
    code.extend([f'    return {score};','}'])
    slots=[(item.word,f'mp_data{i}') for i,item in enumerate(bindings)]
    if block_lookup:
        slots.append(('uchar','mp_blocks'))
    require(len(slots)<=6,'Too many attention buffers')
    macros=['#define MP_DECL '+''.join(f', device const {t} *{n}' for t,n in slots),
            '#define MP_PASS '+''.join(f', {n}' for _,n in slots)]
    return partial(_run,'\n'.join(macros+code),tuple(bindings))


def _run(modifier,bindings,q,k,v,*,scale=None,mask=None,block_data=None,aux=False):
    from .masks import bind
    require(all(type(t) is torch.Tensor and t.is_mps and t.ndim==4 and t.layout==torch.strided
                and t.device==q.device and t.dtype==q.dtype and not t.requires_grad and not t.is_nested
                for t in (q,k,v)) and q.dtype in (torch.float16,torch.bfloat16,torch.float32)
            and not torch.is_autocast_enabled('mps'),'Expected MPS inference tensors')
    require(mask is None or type(mask) is torch.Tensor and not mask.requires_grad)
    check_inference('compiled attention',q)
    buffers=bind(bindings,q,k)
    if block_data is not None:
        buffers.append(block_data)
    result=dense_decode(q,k,v,mask,scale,modifier=modifier,buffers=tuple(buffers),aux=aux)
    require(result is not None,'Unsupported attention geometry, layout or mask')
    record('compiler/fx_attention')
    return result


def create_block_mask(mask_mod,B,H,Q_LEN,KV_LEN,device='cuda',BLOCK_SIZE=128,_compile=False):
    from torch.nn.attention.flex_attention import create_block_mask as create
    require(not _compile,'Compile mask modifiers using the Metal backend')
    target='mps' if str(device) in ('cuda','cuda:0') else device
    return create(mask_mod,B,H,Q_LEN,KV_LEN,device=target,BLOCK_SIZE=BLOCK_SIZE)


def flex_attention(query,key,value,score_mod=None,block_mask=None,scale=None,enable_gqa=False,
                   return_lse=False,kernel_options=None,*,return_aux=None):
    """Inference subset of torch.nn.attention.flex_attention."""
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
    op=_compile(score_mod,mask_mod,block_lookup=lookup)
    aux=return_lse or return_aux is not None
    result=op(query,key,value,scale=scale,block_data=data,aux=aux)
    if not aux:
        return result
    out,stats=result
    if return_lse:
        return out,stats[...,0].contiguous()
    return out,AuxOutput(lse=stats[...,0].contiguous() if return_aux.lse else None,
                         max_scores=stats[...,1].contiguous() if return_aux.max_scores else None)


def cache_attention(q,k,v,scale,causal,window,cap,slopes):
    """Compile suffix-aligned visibility and bias after staging a logical KV row."""
    shift=k.size(1)-q.size(1)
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

    op=compile_attention(score,visible)
    out,stats=op(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),scale=scale,aux=True)
    return out.transpose(1,2).contiguous(),stats[...,0].contiguous()
