"""Execute checked register programs over independent rows on a resident device."""
from functools import wraps
from inspect import Signature,Parameter
import operator

import torch

from .runtime import Unsupported, check_inference, record


def calculate_settings(n):
    if type(n) is not int or not 1<=n<=65536:
        raise Unsupported("Expected a positive block size up to 65536")
    block=1<<(n-1).bit_length()
    return block,32 if block>=32768 else 16 if block>=8192 else 8 if block>=2048 else 4


def ensure_contiguous(fn):
    @wraps(fn)
    def call(ctx,*args,**kwargs):
        def convert(t):
            return t.contiguous() if isinstance(t,torch.Tensor) else t
        return fn(ctx,*(convert(t) for t in args),**{k:convert(t) for k,t in kwargs.items()})
    return call


_OPS={'add':operator.add,'mul':operator.mul,'sub':operator.sub,'div':operator.truediv,
      'neg':operator.neg,'lt':operator.lt,'gt':operator.gt,'eq':operator.eq,'where':torch.where,
      'maximum':torch.maximum,'minimum':torch.minimum,'exp':torch.exp,'log':torch.log,'sqrt':torch.sqrt,'rsqrt':torch.rsqrt}
_REDUCE={'max':torch.amax,'min':torch.amin,'sum':torch.sum,'argmax':torch.argmax}


def _execute(program,inputs,out,block,width):
    rows=len(out)
    lanes=torch.arange(block,dtype=torch.int32,device=out.device)[None,:]
    env={}

    def column_index(key):
        index=env[key].expand(rows,1)
        if index.dtype not in (torch.int32,torch.int64) or not ((index>=0)&(index<width)).all().item():
            raise Unsupported("Row reduction produced an out-of-bounds column")
        return index.long()

    def evaluate(node,start):
        op,*args=node
        if op=='get':
            return env[args[0]]
        if op=='constant':
            dtype=torch.int32 if type(args[0]) is int else torch.float32
            return torch.full((1,1),args[0],dtype=dtype,device=out.device)
        if op=='width':
            return torch.full((1,1),width,dtype=torch.int32,device=out.device)
        if op=='column':
            return lanes+start
        if op=='mask':
            return lanes < width-start
        if op=='gather':
            return inputs[args[0]].gather(1,column_index(args[1]))
        if op=='load':
            src=inputs[args[0]][:,start:start+block]
            if src.size(1)==block:
                return src
            buf=out.new_full((rows,block),args[1])
            buf[:,:src.size(1)].copy_(src)
            return buf
        values=[evaluate(child,start) for child in args]
        if op in _REDUCE:
            return _REDUCE[op](values[0],dim=1,keepdim=True)
        return _OPS[op](*values)

    def execute(instructions,start):
        for op,*args in instructions:
            if op=='loop':
                for j in range(0,width,block):
                    execute(args[0],j)
                    carried={k:env[k] for k in args[1]}
                    env.clear()
                    env.update(carried)
            elif op=='set':
                env[args[0]]=evaluate(args[1],start)
            elif op=='store':
                v=evaluate(args[1],start)
                if args[0] is None:
                    dst=out[:,start:start+block]
                    dst.copy_(v[:,:dst.size(1)])
                else:
                    out.scatter_(1,column_index(args[0]),v.expand(rows,1))
            elif op=='barrier':
                # Every tile has already issued its writes on the same stream.
                # No other program can access this row.
                continue
            else:
                raise Unsupported("Unknown row instruction")
    execute(program,0)


class RowProgram:
    def __init__(self,spec):
        names,self.program,self.dest,self.full_precision=spec
        self.signature=Signature(Parameter(k,Parameter.POSITIONAL_OR_KEYWORD) for k in names)
        self.tiled=any(s[0]=='loop' and any(op[0]=='store' for op in s[1]) for s in self.program)

    def __getitem__(self,grid):
        def run(*args,**kwargs):
            warps=kwargs.pop('num_warps',4)
            bound=self.signature.bind(*args,**kwargs)
            values=list(bound.arguments.values())
            data=values[:-2:2]
            pitches=values[1:-2:2]
            width,block=values[-2:]
            shape=grid(dict(bound.arguments)) if callable(grid) else grid
            if (type(shape) is not tuple or len(shape)!=1
                    or any(type(t) is not int or t<1 for t in (shape[0],width,block,warps,*pitches))
                    or warps not in (1,2,4,8,16,32) or block>65536 or block&(block-1)
                    or (width>block and not self.tiled) or width>4096*block or shape[0]*width>2**26):
                raise Unsupported("Expected a covering row grid and bounded power-of-two tiles")
            rows=shape[0]
            out=data[self.dest]
            for slot,(x,pitch) in enumerate(zip(data,pitches)):
                if (not isinstance(x,torch.Tensor) or x.layout!=torch.strided or x.is_nested
                        or x.device.type not in ('cpu','mps') or x.is_neg()
                        or x.dtype not in (torch.float32,torch.float16,torch.bfloat16)
                        or (slot in self.full_precision and x.dtype!=torch.float32)
                        or x.shape!=(rows,width) or x.stride()!=(pitch,1)
                        or not width<=pitch<2**31
                        or x.storage_offset()+(rows-1)*pitch+((width+block-1)//block)*block>=2**31):
                    raise Unsupported("Expected pitched rows and explicit FP32 casts on reduced-precision loads")
            def overlaps(x,y):
                if x.untyped_storage().data_ptr()!=y.untyped_storage().data_ptr():
                    return False
                def end(t):
                    return t.storage_offset()+(rows-1)*t.stride(0)+width
                return x.storage_offset()<end(y) and y.storage_offset()<end(x)
            if (out.requires_grad or any(x.device!=out.device or overlaps(x,out)
                    for i,x in enumerate(data) if i!=self.dest)):
                raise Unsupported("Expected a separate writable output on the same device")
            check_inference('triton.rows/program',out)
            if out.is_mps:
                from .row_codegen import launch
                launch(self.program,data,self.dest,width,block)
                return
            # Commit only after all indirect addresses have passed their checks.
            temp=out.new_empty(out.shape,dtype=torch.float32)
            chunk=max(1,262144//block)
            for start in range(0,rows,chunk):
                parts=[x[start:start+chunk].float() if i!=self.dest else None for i,x in enumerate(data)]
                _execute(self.program,parts,temp[start:start+chunk],block,width)
            out.copy_(temp)
            record('triton.rows/program')
        return run
