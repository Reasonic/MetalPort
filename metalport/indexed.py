"""Single-axis indexed floating reductions for point and graph workloads."""
from functools import lru_cache
import math
from pathlib import Path
import torch
from .runtime import Unsupported,check_inference,record
from .spatial import _base


@lru_cache(maxsize=1)
def _library():
    return torch.mps.compile_shader(Path(__file__).with_suffix('.metal').read_text())


def scatter(src,index,dim=-1,out=None,dim_size=None,reduce='sum'):
    check_inference('scatter',src)
    if (src.device.type not in ('cpu','mps') or src.dtype!=torch.float32 or src.layout!=torch.strided
            or index.device!=src.device or index.dtype!=torch.int64 or index.ndim!=1
            or index.layout!=torch.strided or type(dim) is not int or not -src.ndim<=dim<src.ndim
            or len(index)!=src.size(dim) or reduce not in ('add','sum','mean')):
        raise Unsupported("Expected FP32 features with a shared int64 index vector and sum or mean")
    dim%=src.ndim
    count=src.size(dim)
    if out is not None:
        if (out.device!=src.device or out.dtype!=src.dtype or out.ndim!=src.ndim or not out.is_contiguous()
                or (out.numel() and any(out.untyped_storage().data_ptr()==t.untyped_storage().data_ptr()
                                        for t in (src,index)))):
            raise Unsupported("Expected independent, contiguous FP32 output storage")
        if dim_size is None:
            dim_size=out.size(dim)
    low,high=(0,-1) if not count else (int(index.min()),int(index.max()))
    rows=high+1 if dim_size is None else dim_size
    shape=list(src.shape)
    shape[dim]=rows
    if (type(rows) is not int or low<0 or high>=rows or (out is not None and tuple(shape)!=out.shape)
            or max(src.numel(),math.prod(shape),count,rows)>=2**31):
        raise Unsupported("Invalid scatter bounds or output shape")
    x=_base(src.movedim(dim,0))
    result=(src.new_zeros(shape).movedim(dim,0).contiguous() if out is None else
            out.movedim(dim,0).clone(memory_format=torch.contiguous_format))
    mean=reduce=='mean'
    if x.numel():
        if src.is_mps:
            ids=index.int().contiguous()
            width=x.numel()//count
            if mean or torch.are_deterministic_algorithms_enabled():
                order=torch.argsort(ids,stable=True).int()
                if count>=rows*256:
                    _library().scatter_grouped(result,x,ids,order,width,count,int(mean),
                                               threads=32*result.numel(),group_size=32)
                    record('scatter/grouped')
                else:
                    _library().scatter_ordered(result,x,ids,order,width,count,int(mean),threads=result.numel())
                    record('scatter/ordered')
            else:
                _library().scatter_atomic(result,x,ids,width,rows,threads=x.numel())
                record('scatter/atomic')
        else:
            result.index_add_(0,index,x)
            if mean:
                denom=torch.bincount(index,minlength=rows).clamp_min(1)
                result.div_(denom.reshape((rows,)+(1,)*(src.ndim-1)))
            record('scatter/torch')
    y=result.movedim(0,dim)
    if out is None:
        return y.contiguous()
    return out.copy_(y)


def scatter_sum(src,index,dim=-1,out=None,dim_size=None):
    return scatter(src,index,dim,out,dim_size,'sum')


scatter_add=scatter_sum


def scatter_mean(src,index,dim=-1,out=None,dim_size=None):
    return scatter(src,index,dim,out,dim_size,'mean')


def segment_coo(src,index,out=None,dim_size=None,reduce="sum"):
    """Reduce sorted FP32 rows on the first axis using the checked scatter path."""
    if (reduce not in ("add","sum") or index.ndim!=1 or index.dtype!=torch.int64
            or index.device!=src.device or index.layout!=torch.strided
            or (index.numel()>1 and bool((index[1:]<index[:-1]).any()))):
        raise Unsupported("Expected a sorted vector of int64 segment IDs and sum reduction")
    return scatter_sum(src,index,0,out,dim_size)
