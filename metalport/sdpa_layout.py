"""Preserve short, noncontiguous query semantics in PyTorch MPS attention."""
import torch
from torch.overrides import TorchFunctionMode
from .runtime import record

SDPA=torch.nn.functional.scaled_dot_product_attention


def checked(*args,**kwargs):
    q=args[0] if args else kwargs.get('query')
    if (isinstance(q,torch.Tensor) and q.is_mps and q.ndim in (3,4)
            and 1<=q.size(-2)<=8 and not torch.is_grad_enabled()):
        def argument(index,name,default=None):
            return args[index] if len(args)>index else kwargs.get(name,default)
        k=argument(1,'key')
        v=argument(2,'value')
        mask=argument(3,'attn_mask')
        if (all(isinstance(t,torch.Tensor) and t.ndim==q.ndim and t.layout==torch.strided
                and t.device==q.device and t.dtype==q.dtype and not t.is_nested for t in (q,k,v))
                and not argument(4,'dropout_p',0.) and not argument(5,'is_causal',False)
                and not kwargs.get('enable_gqa',False) and k.shape==v.shape
                and q.shape[:-2]==k.shape[:-2] and q.size(-1)==k.size(-1)
                and (mask is None or (isinstance(mask,torch.Tensor) and mask.ndim<=q.ndim))):
            # The MPS unbatched short-query path can crash. Preserve the
            # head and mask axes by adding one leading batch dimension.
            if q.ndim==3:
                promoted=list(args)
                for i,(name,t) in enumerate(zip(('query','key','value'),(q,k,v))):
                    if i<len(promoted):
                        promoted[i]=t.unsqueeze(0)
                    else:
                        kwargs[name]=t.unsqueeze(0)
                record('attention/unbatched_short')
                return checked(*promoted,**kwargs).squeeze(0)
            # Repeated low-precision decode with a long cache can return
            # incorrect values on MPS 2.9.1 even for contiguous operands.
            # An all-valid mask selects the masked path, without copying K/V.
            if mask is None and q.dtype in (torch.float16,torch.bfloat16) and k.size(-2)>=1024:
                valid=torch.ones((1,k.size(-2)),dtype=torch.bool,device=q.device)
                if len(args)>3:
                    args=(*args[:3],valid,*args[4:])
                else:
                    kwargs['attn_mask']=valid
                record('attention/long_cache_mask')
    # MPS 2.9.1 can misread B,H,Q,D views in its short-query attention kernel.
    # Only the query needs materializing. Leave the potentially long cache alone.
    if (isinstance(q,torch.Tensor) and q.is_mps and q.layout==torch.strided and q.ndim==4
            and 1<=q.size(-2)<=8 and not q.is_contiguous()):
        if args:
            args=(q.contiguous(),*args[1:])
        else:
            kwargs['query']=q.contiguous()
        record('attention/short_query_copy')
    return SDPA(*args,**kwargs)


class ExternalGuard(TorchFunctionMode):
    """For source placement with attention inside untransformed dependencies."""
    def __torch_function__(self,func,types,args=(),kwargs=None):
        if func is SDPA:
            return checked(*args,**(kwargs or {}))
        return func(*args,**kwargs) if kwargs else func(*args)
