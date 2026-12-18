"""Validate forward BlockMask metadata and bind FX-indexed tensors."""
from dataclasses import dataclass

import torch

from .ir import require


@dataclass(frozen=True)
class Binding:
    tensor: torch.Tensor
    dims: tuple
    dtype: torch.dtype
    indices: tuple
    word: str
    trainable: bool

    @property
    def needs_scatter(self):
        return len(set(self.indices))!=len(self.indices) or not set(self.indices)<=set("bhqk")


def capture(node,env,bindings, *, allow_grad=False):
    source,index=node.args
    tensor=env[source]
    indices=index if isinstance(index,tuple) else (index,)
    require(type(tensor) in (torch.Tensor,torch.nn.Parameter) and tensor.ndim==len(indices) and 1<=tensor.ndim<=4)
    names=[]
    for i in indices:
        if type(i) is int:
            require(abs(i)<2**31,'Invalid constant index')
            names.append(str(i))
            continue
        item=env.get(i)
        require(type(item) is tuple and item[1]=='int','Expected integer capture index')
        names.append(item[0])
    types={torch.float32:('float','float'),torch.int32:('int','int'),torch.int64:('int','int'),torch.bool:('uchar','bool'),
           torch.float16:('half','float'),torch.bfloat16:('bfloat','float')}
    require(tensor.dtype in types,f'Unsupported captured tensor dtype {tensor.dtype}')
    word,kind=types[tensor.dtype]
    require(tensor.layout==torch.strided and 0<tensor.numel()<2**31)
    if tensor.requires_grad:
        require(allow_grad and kind=="float" and tensor.numel()<=2**24,
                "Expected a bounded floating-point table in the score modifier")
    binding=Binding(tensor,tuple(tensor.shape),tensor.dtype,tuple(names),word,tensor.requires_grad)
    slot=next((j for j,t in enumerate(bindings) if t.tensor is tensor and t.indices==binding.indices),None)
    if slot is None:
        slot=len(bindings)
        bindings.append(binding)
    expr='0'
    for axis,name in enumerate(names):
        if name not in ('b','h','q','k'):
            name=f'mp_checked_index({name},{tensor.size(axis)},mp_fault)'
        expr=f'({expr}*{tensor.size(axis)}+{name})'
    return f'{kind}(mp_data{slot}[{expr}])',kind,slot,expr


def needs_guard(bindings):
    return any(name not in ('b','h','q','k') for item in bindings for name in item.indices)


CHECK_INDEX="""
inline int mp_checked_index(int i,int n,device atomic_uint *err) {
    if(i>=-n && i<n) return i<0 ? i+n : i;
    atomic_store_explicit(err,1u,memory_order_relaxed);
    return 0;
}
"""


def bind(bindings,q,k):
    limits=dict(b=q.size(0),h=q.size(1),q=q.size(2),k=k.size(2))
    buffers=[]
    for item in bindings:
        t=item.tensor
        require(t.device==q.device and tuple(t.shape)==item.dims and t.dtype==item.dtype
                and t.requires_grad==item.trainable and not t.is_neg() and not t.is_conj()
                and all(limits.get(name,0)<=n for name,n in zip(item.indices,item.dims)),
                'Captured tensor device, shape or index mismatch')
        if t.dtype == torch.int64:
            # Captures may change between calls. Check before narrowing each launch.
            require(((t >= -(2**31)) & (t < 2**31)).all().item(),
                    'Captured int64 value outside signed 32-bit range')
            t=t.to(torch.int32)
        t=t.contiguous()
        buffers.append(t.clone() if t.storage_offset() else t)
    return buffers


def blocks(mask,q,k):
    """One byte per metadata block. Never expand the token-by-token mask."""
    from torch.nn.attention.flex_attention import BlockMask
    require(isinstance(mask,BlockMask) and tuple(mask.seq_lengths)==(q.size(2),k.size(2)),
            'BlockMask length mismatch')
    qr,kr=mask.BLOCK_SIZE
    require(all(type(x) is int and 0<x<2**31 for x in (qr,kr)))
    rows=(q.size(2)+qr-1)//qr
    cols=(k.size(2)+kr-1)//kr
    counts=mask.kv_num_blocks
    require(counts.ndim==3)
    b,h,m=counts.shape
    require(b in (1,q.size(0)) and h in (1,q.size(1)) and m==rows and b*h*m*cols<=2**24,
            'BlockMask metadata shape or size unsupported')
    data=torch.zeros((b*h*m,cols),device='cpu',dtype=torch.uint8)
    for tag,num,idx in ((1,counts,mask.kv_indices),(2,mask.full_kv_num_blocks,mask.full_kv_indices)):
        if tag==2 and num is None and idx is None:
            continue
        require(type(num) is torch.Tensor and type(idx) is torch.Tensor and num.shape==counts.shape
                and idx.ndim==4 and idx.shape[:3]==counts.shape and idx.numel()<=2**24
                and num.dtype in (torch.int32,torch.int64) and idx.dtype in (torch.int32,torch.int64),
                'Invalid forward block metadata')
        n=num.cpu().reshape(-1)
        require(((n>=0)&(n<=min(cols,idx.size(3)))).all().item(),'Invalid block count')
        if idx.size(3)==0:
            continue
        indices=idx.cpu().reshape(n.numel(),-1)
        r,c=torch.where(torch.arange(indices.size(1),device='cpu')[None,:]<n[:,None])
        selected=indices[r,c].long()
        require(((selected>=0)&(selected<cols)).all().item(),'Block index out of bounds')
        linear=r*cols+selected
        require(linear.unique().numel()==linear.numel() and not data[r,selected].any().item(),
                'Repeated or conflicting blocks')
        data[r,selected]=tag
    lookup=f'mp_blocks[(((b%{b})*{h}+(h%{h}))*{rows}+(q/{qr}))*{cols}+(k/{kr})]'
    return data.to(q.device),lookup
