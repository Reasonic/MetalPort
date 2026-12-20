"""Validate physical page ownership and logical token positions before cache writes."""
from collections import Counter
import torch
from .runtime import Unsupported, record


def writable(cache):
    """Prove disjoint addresses even for transposed or padded cache axes."""
    if (cache.layout!=torch.strided or cache.is_neg() or cache.is_conj()
            or cache.requires_grad or cache.is_nested):
        return False
    return _span(cache.shape,cache.stride(),cache.storage_offset())


def _span(shape,strides,offset):
    span=1
    for stride,count in sorted(zip(strides,shape)):
        if count>1:
            if stride<span:
                return False
            span+=(count-1)*stride
    return span+offset<2**31


def disjoint_planes(k,v):
    """Prove that K and V could be unbound from one nonoverlapping tensor."""
    # Slicing or reshaping one token may change singleton strides without
    # changing a single address. Compare only axes that can advance.
    if (k.shape!=v.shape or k.dtype!=v.dtype or
            any(n>1 and a!=b for n,a,b in zip(k.shape,k.stride(),v.stride()))):
        return False
    a,b=sorted((k.storage_offset(),v.storage_offset()))
    return _span((2,*k.shape),(b-a,*k.stride()),a)


def pages(table,cache,sizes,added=0):
    if (not isinstance(table,torch.Tensor) or table.ndim!=2 or table.dtype!=torch.int32
            or table.device!=cache.device or table.size(0)!=len(sizes) or not cache.size(0)
            or cache.size(1)<256 or cache.size(1)%256):
        raise Unsupported("Expected int32 rows on the cache device and pages in multiples of 256")
    width=cache.size(1)
    rows=table.tolist()
    # Include reserved but not yet populated pages. A write cannot modify any
    # other logical slot in the supplied table, even an inactive reservation.
    owners=Counter(v for row in rows for v in row if v!=-1)
    if any(v<0 or v>=len(cache) for v in owners):
        raise Unsupported("Physical page outside the cache")
    for n,row in zip(sizes,rows):
        live=(n+added+width-1)//width
        if (n<0 or live>len(row) or -1 in row[:live] or len(set(row[:live]))!=live
                or (added and any(owners[p]!=1 for p in row[n//width:live]))):
            raise Unsupported("Missing, overlapping or shared writable KV pages")
    return rows


def read(cache,row,n):
    if isinstance(row,int):
        return cache[row,:n]
    width=cache.size(1)
    if n<=width:
        return cache[row[0] if n else 0,:n]
    return torch.cat([cache[row[i//width],:min(width,n-i)] for i in range(0,n,width)])


def write(cache,row,n,new):
    if isinstance(row,int):
        cache[row,n:n+len(new)].copy_(new)
        return
    start=0
    while start<len(new):
        page,slot=divmod(n+start,cache.size(1))
        count=min(len(new)-start,cache.size(1)-slot)
        cache[row[page],slot:slot+count].copy_(new[start:start+count])
        start+=count


def validate_rotation(q,k,cos,sin,sizes,interleaved,advance):
    if (k is None or type(interleaved) is not bool or not isinstance(cos,torch.Tensor)
            or not isinstance(sin,torch.Tensor) or cos.ndim!=2 or sin.shape!=cos.shape
            or cos.device!=q.device or sin.device!=q.device or sin.dtype!=cos.dtype
            or cos.dtype not in (torch.float32,q.dtype) or not 0<2*cos.size(1)<=q.size(-1)
            or cos.size(1)%8 or max(sizes)+max(k.size(1),q.size(1) if advance else 1)>len(cos)):
        raise Unsupported("Expected appended keys and compatible rotary tables with sufficient positions")


def rotate(q,k,cos,sin,sizes,interleaved,advance,*,compiled=False):
    validate_rotation(q,k,cos,sin,sizes,interleaved,advance)
    if compiled and q.numel() and k.numel():
        from .compiler.rotary import rotate as rotate_pair
        return rotate_pair(q,k,cos,sin,sizes,interleaved,advance)
    d=cos.size(1)
    def apply(x,start,step):
        end=start+(len(x) if step else 1)
        c,s=cos[start:end,None].float(),sin[start:end,None].float()
        head=x[...,:2*d].float()
        if interleaved:
            a,b=head[...,::2],head[...,1::2]
        else:
            a,b=head.chunk(2,-1)
        first,second=a*c-b*s,a*s+b*c
        y=torch.stack((first,second),-1).flatten(-2) if interleaved else torch.cat((first,second),-1)
        return torch.cat((y.to(x.dtype),x[...,2*d:]),-1)
    record('flash_attn_kvcache/rotary_fp32')
    return (torch.stack([apply(x,n,advance) for x,n in zip(q,sizes)]),
            torch.stack([apply(x,n,True) for x,n in zip(k,sizes)]))
