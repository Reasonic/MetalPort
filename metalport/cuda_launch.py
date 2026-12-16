"""Checked MPS launch of the restricted CUDA numeric plan."""
from dataclasses import replace
from functools import lru_cache
from math import prod
import numpy as np
import torch

from .cuda_subset import metal
from .runtime import Unsupported, record


@lru_cache(maxsize=32)
def _kernel(plan,offsets=()):
    return torch.mps.compile_shader(metal(plan,offsets)).compute


def launch(plan,grid,block,args,shared_mem,stream):
    from .cupy_ops import _tensor, _device
    ndim=3 if 'depth' in plan.args else 2 if plan.layouts else 1
    if (_device().type!='mps' or stream is not None or type(shared_mem) is not int or not isinstance(args,tuple)
            or len(args)!=len(plan.args) or any(not isinstance(t,tuple) or len(t)!=ndim
            or any(type(v) is not int or not 0<v<2**31 for v in t) for t in (grid,block))
            or prod(block)>1024 or (ndim==3 and block[2]>64)
            or any(g*b>=2**31 for g,b in zip(grid,block)) or (plan.tile and block!=(plan.tile,)*ndim)):
        raise Unsupported("Expected MPS with a matching grid and block")
    dynamic=plan.dynamic_shared
    if dynamic:
        # The accepted AST only indexes one float per lane. Specialize after
        # checking the actual launch, so the shader cache also keys on width.
        width=block[0]
        if shared_mem!=4*width or (plan.reduction and (width<2 or width & (width-1))):
            raise Unsupported("Expected one float per lane and a power-of-two reduction width")
        plan=replace(plan,tile=width,dynamic_shared=False)
    elif shared_mem:
        raise Unsupported("Unexpected dynamic shared memory on a static kernel")
    outputs={i:_tensor(args[i]) for i,k in enumerate(plan.args) if k=='write'}
    out=outputs[plan.output]
    storage={v.untyped_storage().data_ptr() for v in outputs.values()}
    if len(storage)!=len(outputs):
        raise Unsupported("Each output must use independent storage")
    n=out.numel()
    if plan.reduction:
        n=_tensor(args[plan.args.index('read')]).numel()
        if out.numel()!=grid[0]:
            raise Unsupported("Expected one reduction result per block")
    if plan.layouts:
        dims=[args[plan.args.index(key)] for key in ('width','height','depth')[:ndim]]
        if any(type(v) is not np.int32 or v<=0 for v in dims):
            raise Unsupported("Expected positive int32 extents")
        sizes=dict(zip('xyz',map(int,dims)))
        n=prod(sizes.values())
        if (n>=2**31
                or grid!=tuple((v-1)//b+1 for v,b in zip(sizes.values(),block))
                or any(g>65535 for g in grid[1:])):
            raise Unsupported("Expected an exact covering grid and matching packed extents")
    elif plan.grid_stride:
        # The final loop increment must still fit the original signed counter.
        if n < 1 or n-1+grid[0]*block[0] >= 2**31:
            raise Unsupported("Grid stride can overflow the signed induction variable")
        # The proof excludes block-local effects. Avoid issuing a Metal group
        # of one for each element when the original launch is intentionally tiny.
        block=(256,)
        grid=((n+block[0]-1)//block[0],)
    elif not n or grid[0]!=(n+block[0]-1)//block[0] or (not plan.bound and grid[0]*block[0]!=n):
        raise Unsupported("Expected an exact covering launch")
    values=[]
    offsets={}
    for i,(kind,arg) in enumerate(zip(plan.args,args)):
        if kind=='scalar':
            if type(arg) is not np.float32 or not np.isfinite(arg):
                raise Unsupported("Expected a finite FP32 scalar")
            values.append(float(arg))
        elif kind in ('width','height','depth','pitch'):
            if type(arg) is not np.int32 or arg<=0:
                raise Unsupported("Expected positive int32 dimensions and row pitches")
            values.append(int(arg))
        elif kind=='size':
            if type(arg) is not np.int32 or int(arg)!=n:
                raise Unsupported("Expected int32 length matching all buffers")
            values.append(n)
        else:
            t=_tensor(arg)
            expected=n
            if ndim==3:
                expected=prod(sizes[k] for k in plan.layouts[i])
            elif ndim==2:
                layout=plan.layouts[i]
                if isinstance(layout,tuple):
                    direction,slot=layout
                    rows,cols=('y','x') if direction=='i' else ('x','y')
                    pitch=args[slot]
                    if type(pitch) is not np.int32 or int(pitch)<sizes[cols]:
                        raise Unsupported("Expected an int32 row pitch covering the logical width")
                    expected=int(pitch)*sizes[rows]
                    if expected>=2**31:
                        raise Unsupported("Pitched storage exceeds signed indexing limits")
                else:
                    expected=sizes.get(layout,n)
            if plan.reduction and kind=='write':
                expected=grid[0]
            if (t.layout!=torch.strided or t.is_neg() or not t.is_contiguous()
                    or t.dtype!=torch.float32 or t.numel()!=expected
                    or (kind=='read' and t.untyped_storage().data_ptr() in storage)):
                raise Unsupported("Expected correctly sized contiguous FP32 buffers with independent output")
            # The Metal shader receives the allocation's base and a checked
            # element offset, avoiding whole-buffer staging of narrow views.
            start=t.storage_offset()
            if start:
                if start+t.numel()>=2**31:
                    raise Unsupported("Offset plus launch span exceeds signed indexing limits")
                offsets[i]=start
                t=t.as_strided((start+t.numel(),),(1,),0)
            values.append(t)
    values.extend(offsets.values())
    kernel=_kernel(plan,tuple(offsets)) if offsets else _kernel(plan)
    if plan.layouts:
        kernel(*values,threads=tuple(g*b for g,b in zip(grid,block)),group_size=block)
        if 'pitch' in plan.args:
            record('cuda_subset/pitched')
        if plan.tile:
            record('cuda_subset/tile_transpose')
        record('cuda_subset/volume' if ndim==3 else 'cuda_subset/plane')
    else:
        kernel(*values,threads=grid[0]*block[0],group_size=block[0])
        if plan.updates:
            record('cuda_subset/phased')
        if plan.extra_tiles:
            record('cuda_subset/multi_tile')
        if plan.grid_stride:
            record('cuda_subset/grid_stride')
        if plan.reduction:
            record('cuda_subset/reduce_'+plan.reduction)
    if offsets:
        record('cuda_subset/direct_offset')
    if plan.extra_stores:
        record('cuda_subset/multiple_outputs')
    if dynamic:
        record('cuda_subset/dynamic_shared')
    record('cuda_subset/metal')
