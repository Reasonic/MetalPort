"""Choose bounded FP32 attention and guard short-query PyTorch MPS layouts."""
import torch
from torch.overrides import TorchFunctionMode
from .runtime import record

SDPA=torch.nn.functional.scaled_dot_product_attention


def _dense_fp32(q, k, v):
    """Limit the two full FP32 score buffers to 256 MiB combined."""
    if (any(type(x) is not torch.Tensor or x.is_nested or x.layout != torch.strided
            or x.ndim != 4 or x.dtype != torch.float32 or x.device != q.device
            or x.stride(-1) != 1 or x.is_neg() for x in (q, k, v))
            or k.shape != v.shape or q.shape[:2] != k.shape[:2] or q.size(-1) != k.size(-1)
            or torch.is_autocast_enabled("mps")):
        return None
    b, h, m, d = q.shape
    n = k.size(2)
    if not (min(m, n) >= 256 and d in (32, 64, 80, 96, 128) and 2**20 <= b*h*m*n <= 2**25):
        return None
    # The 2.14 MPS implementation changes reduction order. Preserve
    # native results on builds outside the validated split-matmul path.
    if not torch.__version__.startswith("2.9."):
        out = SDPA(q,k,v)
        record("attention/dense_fp32")
        record("attention/dense_fp32_native")
        return out
    from .autotune import mps_ready, select, torch_exact

    def split():
        # Scale before matmul only for an exact binary shift.
        scores = (q * 0.125) @ k.mT if d == 64 else (q @ k.mT).mul_(d**-0.5)
        weights = scores.softmax(-1)
        del scores
        return weights @ v

    record("attention/dense_fp32")
    routes = {"native": lambda: SDPA(q, k, v), "split": split}
    if mps_ready():
        sig = (b, h, m, n, d, *(tuple(x.stride()) for x in (q, k, v)))
        choice = select("dense_fp32", sig, routes, torch.mps.synchronize, torch_exact)
        if choice == "split":
            return split()
    record("attention/dense_fp32_native")
    return routes["native"]()


def checked(*args,**kwargs):
    q=args[0] if args else kwargs.get('query')
    if (len(args)==3 and type(q) is torch.Tensor and q.is_mps and not q.is_nested
            and q.ndim==4 and q.size(2)>=128 and not torch.is_grad_enabled()
            and type(args[1]) is type(args[2]) is torch.Tensor
            and not args[1].is_nested and args[1].ndim==4
            and kwargs.keys() <= {"attn_mask","dropout_p","is_causal","scale","enable_gqa"}
            and (kwargs.get("attn_mask") is None or kwargs.get("is_causal",False) is False)
            and type(kwargs.get("dropout_p",0)) in (float,int) and kwargs.get("dropout_p",0)==0
            and type(kwargs.get("is_causal",False)) is bool
            and type(kwargs.get("enable_gqa",False)) is bool
            and (kwargs.get("enable_gqa") or q.size(1)==args[1].size(1))
            and (not kwargs.get("is_causal") or q.size(2)==args[1].size(2))):
        from .tiled import preferred
        out=preferred(*args,scale=kwargs.get("scale"),mask=kwargs.get("attn_mask"),
                      window=(-1,0 if kwargs.get("is_causal") else -1))
        if out is not None:
            return out
    if (len(args)==3 and type(q) is torch.Tensor and q.is_mps and not q.is_nested
            and q.ndim==4 and q.size(2)>=256 and q.dtype==torch.float32
            and not torch.is_grad_enabled()
            and kwargs.keys() <= {"attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa"}
            and kwargs.get("attn_mask") is None and kwargs.get("scale") is None
            and kwargs.get("is_causal", False) is False and kwargs.get("enable_gqa", False) is False
            and type(kwargs.get("dropout_p", 0)) in (int, float) and kwargs.get("dropout_p", 0)==0):
        out = _dense_fp32(*args)
        if out is not None:
            return out
    if (isinstance(q,torch.Tensor) and q.is_mps and q.ndim in (3,4)
            and 1<=q.size(-2)<=8 and not torch.is_grad_enabled()):
        def argument(index,name,default=None):
            return args[index] if len(args)>index else kwargs.get(name,default)
        k=argument(1,'key')
        v=argument(2,'value')
        mask=argument(3,'attn_mask')
        # Explicit GQA with unequal head counts bypasses the ordinary
        # long-cache mask guard. Keep invalid calls on PyTorch's own path.
        # Also cover ordinary equal-head calls when the native route
        # needs mixed FP32 masks or unequal key and value widths.
        ordinary=(q.ndim==4 and type(kwargs.get('enable_gqa',False)) is bool
                  and all(type(t) is torch.Tensor and not t.is_nested and t.ndim==4
                          and t.size(1)==q.size(1) for t in (k,v))
                  and (v.size(3)!=q.size(3) or type(mask) is torch.Tensor and mask.dtype==torch.float32))
        grouped=(kwargs.get('enable_gqa') is True and type(k) is torch.Tensor and not k.is_nested
                 and k.ndim==q.ndim and k.size(-3)<q.size(-3))
        if ((grouped or ordinary)
                and q.dtype in (torch.float16,torch.bfloat16)
                and not torch.is_autocast_enabled('mps')
                and len(args)<=6 and kwargs.keys()<=set(('query','key','value','attn_mask',
                    'dropout_p','is_causal')[len(args):])|{'scale','enable_gqa'}
                and type(argument(4,'dropout_p',0.)) in (float,int)
                and argument(4,'dropout_p',0.)==0 and argument(5,'is_causal',False) is False
                and all(type(t) is torch.Tensor and t.ndim==q.ndim and not t.is_nested
                        and t.device==q.device and t.dtype==q.dtype for t in (q,k,v))
                and (mask is None or type(mask) is torch.Tensor and not mask.is_nested and mask.ndim<=q.ndim)):
            from .infer_paged import dense_decode
            unbatched=q.ndim==3
            tensors=(q.unsqueeze(0),k.unsqueeze(0),v.unsqueeze(0)) if unbatched else (q,k,v)
            native = SDPA if grouped and not unbatched and mask is not None else None
            result=dense_decode(*tensors,mask,kwargs.get('scale'),native=native)
            if result is not None:
                if unbatched:
                    record('attention/unbatched_short')
                    return result.squeeze(0)
                return result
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


class fp32_sdpa(TorchFunctionMode):
    """Opt in to FP32 attention inside a lower-precision MPS inference model.

    Enter this scope around prefill and capture as well as any eager reference.
    The casts are part of the graph. Replay needs no Python mode.
    """

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is SDPA and not torch.is_grad_enabled():
            return self._attention(*args, **(kwargs or {}))
        return func(*args, **(kwargs or {}))

    @staticmethod
    def _attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
                   *, scale=None, enable_gqa=False):
        dtype = query.dtype
        promote = (
            dtype in (torch.float16, torch.bfloat16)
            and all(type(x) is torch.Tensor and x.is_mps and not x.is_nested
                    and x.dtype == dtype for x in (query, key, value))
            and not torch.is_autocast_enabled("mps") and dropout_p == 0
            and (attn_mask is None or type(attn_mask) is torch.Tensor
                 and attn_mask.dtype in (dtype, torch.bool, torch.float32))
        )
        if promote:
            query, key, value = query.float(), key.float(), value.float()
            if attn_mask is not None and attn_mask.dtype == dtype:
                attn_mask = attn_mask.float()
            record("attention/fp32_sdpa")
        result = SDPA(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                      is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
        return result.to(dtype) if promote else result
