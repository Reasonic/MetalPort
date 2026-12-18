"""FlashAttention 2 compatibility with suffix-aligned masks and checked cache updates."""
import math

import torch
from torch.nn import functional as F

from .runtime import Adapter, Unsupported, dispatch, record, check_inference
from . import cache_pages
from ._compiler_state import export_attention


def _heads(q, k, v):
    if (q.ndim != 4 or k.ndim != 4 or k.shape != v.shape or
            any(size < 1 for size in (q.shape[0], *q.shape[2:], *k.shape[2:])) or
            q.shape[0] != k.shape[0] or q.shape[2] % k.shape[2] or q.shape[3] != k.shape[3] or
            q.device.type not in {"cpu", "mps", "cuda"} or
            q.dtype not in (torch.float32, torch.float16, torch.bfloat16) or
            any(x.dtype != q.dtype or x.device != q.device for x in (k, v))):
        raise Unsupported("Expected BTHD with matching dtype/device and a whole number of queries per KV head")


def _options(q, dropout, scale, window, cap, slopes, probs, batch):
    if dropout != 0:
        from .compiler.attention_math import enabled
        if not (enabled() and torch.is_grad_enabled() and type(dropout) in (int,float)
                and 0 < dropout < 1):
            raise Unsupported("Use attention_math for training with dropout")
    if probs:
        raise Unsupported("Dropout and attention probability outputs are unavailable")
    if (not isinstance(window, (list, tuple)) or len(window) != 2 or
            any(type(v) is not int or v < -1 for v in window)):
        raise Unsupported("Expected a pair of nonnegative window sizes or -1 for unbounded")
    if (type(cap) not in (int, float) or not math.isfinite(cap) or cap < 0 or
            scale is not None and (type(scale) not in (int, float) or not math.isfinite(scale))):
        raise Unsupported("Expected finite attention scale and nonnegative softcap")
    if slopes is not None and (not isinstance(slopes, torch.Tensor) or slopes.device != q.device or
            slopes.dtype != torch.float32 or slopes.shape not in ((q.shape[-2],), (batch, q.shape[-2]))):
        raise Unsupported("Expected FP32 ALiBi slopes per head or batch and head")


def _expand(q, k, v):
    ratio = q.shape[2] // k.shape[2]
    if ratio == 1:
        return k, v
    return k.repeat_interleave(ratio, dim=2), v.repeat_interleave(ratio, dim=2)


def inference_sdpa(q,k,v,*,attn_mask,is_causal,scale):
    """Honor explicit operand types inside autocast. Avoid low-precision MPS scores."""
    from .sdpa_layout import checked
    sdpa = checked if q.is_mps else F.scaled_dot_product_attention
    if q.is_mps and q.dtype==torch.bfloat16:
        with torch.autocast('mps',enabled=False):
            if attn_mask is not None and attn_mask.is_floating_point():
                attn_mask=attn_mask.float()
            out=sdpa(q.float(),k.float(),v.float(),
                    attn_mask=attn_mask,is_causal=is_causal,scale=scale)
            record('attention/bf16_to_fp32')
            return out.to(q.dtype)
    if torch.is_autocast_enabled(q.device.type):
        with torch.autocast(q.device.type,enabled=False):
            return sdpa(q,k,v,attn_mask=attn_mask,is_causal=is_causal,scale=scale)
    return sdpa(q,k,v,attn_mask=attn_mask,is_causal=is_causal,scale=scale)


def _sdpa(q, k, v, scale, causal):
    nq, nk = q.shape[1], k.shape[1]
    if not nq or not nk:
        return torch.zeros_like(q)
    if q.is_mps and min(nq,nk)>=128 and (causal or q.size(2)!=k.size(2) or q.dtype==torch.bfloat16):
        from .tiled import preferred
        out=preferred(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),
                      scale=scale,window=(-1,0 if causal else -1))
        if out is not None:
            return out.transpose(1,2).contiguous()
    # Only send nonempty rows to SDPA. MPS can return nonzero fully masked rows.
    if causal and nq > nk:
        valid = _sdpa(q[:, -nk:], k, v, scale, True)
        return torch.cat((torch.zeros_like(q[:, :nq-nk]), valid), 1)
    mask = None
    if causal and nq != nk:
        if nq > 1:
            mask = torch.arange(nk, device=q.device) <= (
                torch.arange(nq, device=q.device)[:, None] + nk - nq)
        causal = False
    # Read grouped K/V before expansion. A single suffix query sees every
    # key. For multiple queries the mask above is aligned to the cache end.
    if (q.is_mps and nq <= 8 and 1024 <= nk <= 32768 and q.size(2) > k.size(2)
            and q.dtype in (torch.float16, torch.float32)
            and all(type(t) is torch.Tensor and not t.is_nested for t in (q, k, v))
            and not torch.is_autocast_enabled("mps")):
        from .infer_paged import dense_decode
        out = dense_decode(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), mask, scale)
        if out is not None:
            record("attention/flash_grouped")
            return out.transpose(1, 2).contiguous()
    k, v = _expand(q, k, v)
    out = inference_sdpa(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        attn_mask=mask, is_causal=causal, scale=scale)
    return out.transpose(1, 2).contiguous()


def _windowed(q, k, v, scale, causal, window, cap, slopes):
    b, nq, h, width = q.shape
    nk = k.shape[1]
    if not nq or not nk:
        return torch.zeros_like(q)
    left, right = window
    if causal:
        right = 0
    if q.is_mps and not cap and slopes is None:
        from .tiled import preferred
        out=preferred(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),
                      scale=scale,window=(left,right))
        if out is not None:
            return out.transpose(1,2).contiguous()
    scale = width ** -.5 if scale is None else scale
    # Limit temporary scores and restrict K/V slices before repeating KV heads.
    tile = max(1, min(512, (4 << 20) // (b*h*nk)))
    chunks = []
    for start in range(0, nq, tile):
        end = min(nq, start + tile)
        lo = max(0, start + nk - nq - left) if left >= 0 else 0
        hi = min(nk, end + nk - nq + right) if right >= 0 else nk
        x = q[:, start:end]
        if hi <= lo:
            chunks.append(torch.zeros_like(x))
            continue
        keys, values = _expand(x, k[:, lo:hi], v[:, lo:hi])
        delta = torch.arange(lo, hi, device=q.device) - (
            torch.arange(start, end, device=q.device)[:, None] + nk - nq)
        valid = (delta >= -left if left >= 0 else torch.ones_like(delta, dtype=torch.bool))
        if right >= 0:
            valid = valid & (delta <= right)
        logits = (x.transpose(1, 2).float() @ keys.transpose(1, 2).transpose(-1, -2).float()) * scale
        if cap:
            logits = cap * torch.tanh(logits / cap)
        if slopes is not None:
            logits = logits - slopes.reshape(-1, h, 1, 1) * delta.abs().float()
        live = valid.any(-1, keepdim=True)
        logits = logits.masked_fill(~valid, -torch.inf).masked_fill(~live, 0)
        weights = logits.softmax(-1).masked_fill(~live, 0)
        y = weights @ values.transpose(1, 2).float()
        chunks.append(y.transpose(1, 2).to(q.dtype))
    return torch.cat(chunks, 1).contiguous()


_STANDARD = Adapter("sdpa", _sdpa)


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False,
                    window_size=(-1, -1), softcap=0.0, alibi_slopes=None,
                    deterministic=False, return_attn_probs=False):
    if export_attention.get():
        _heads(q, k, v)
        _options(q, dropout_p, softmax_scale, window_size, softcap, alibi_slopes,
                 return_attn_probs, q.size(0))
        from .compiler.flash_export import flash_inference
        if alibi_slopes is not None and alibi_slopes.ndim != 1:
            raise Unsupported("Expected per-head slopes in exported attention")
        return flash_inference(q, k, v, causal, softmax_scale, *window_size,
                               float(softcap), alibi_slopes)
    # An ordinary dense call operates entirely on placed tensors. Preserve
    # per-operation interception for tuning, custom adapters and subclasses.
    from .runtime import _active
    state = _active.get()
    args = (q, k, v, dropout_p, softmax_scale, causal, window_size, softcap, alibi_slopes, return_attn_probs)
    if (state and state[0].type == "mps" and not state[1] and state[3] is None
            and type(q) is type(k) is type(v) is torch.Tensor
            and type(window_size) is tuple and len(window_size) == 2
            and all(type(x) is int and x == -1 for x in window_size)
            and type(causal) is bool and type(dropout_p) in (int, float)
            and (softmax_scale is None or type(softmax_scale) in (int, float))
            and type(return_attn_probs) is bool
            and alibi_slopes is None and type(softcap) in (float, int) and not softcap):
        from .placement import placed_call
        return placed_call(_flash, *args)
    return _flash(*args)


def _flash(q, k, v, dropout_p, softmax_scale, causal, window_size, softcap, alibi_slopes, return_attn_probs):
    _heads(q, k, v)
    _options(q, dropout_p, softmax_scale, window_size, softcap, alibi_slopes, return_attn_probs, len(q))
    if torch.is_grad_enabled():
        from ._compiler_state import enabled
        from .placement import _active, placed_call
        state = _active.get()
        if (enabled() and state and state.training and state.device == "mps" and q.is_mps):
            from .compiler import attention_math
            if attention_math.enabled():
                def run():
                    out = attention_math.attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),
                        dropout=dropout_p,causal=causal,scale=softmax_scale,suffix=True,
                        window=tuple(window_size),cap=softcap,slopes=alibi_slopes)
                    return out.transpose(1,2).contiguous()
                return placed_call(run)
            from .compiler.attention import training_attention
            return placed_call(training_attention, q, k, v, softmax_scale, causal,
                               tuple(window_size), softcap, alibi_slopes)
        raise Unsupported("Use compiler mode and metalport.training.enable for FlashAttention gradients")
    if tuple(window_size) == (-1, -1) and not softcap and alibi_slopes is None:
        return dispatch("flash_attn_func", _STANDARD, q, k, v, softmax_scale, causal)
    with torch.autocast(q.device.type,enabled=False):
        if q.dtype==torch.bfloat16:
            record("attention/bf16_to_fp32")
        return dispatch("flash_attn_masked", Adapter("tiled", _windowed), q, k, v, softmax_scale,
                        causal, window_size, softcap, alibi_slopes)


def _unpack(t, ndim, count):
    if t.ndim != ndim or t.shape[-3] != count:
        raise Unsupported(f"Expected rank {ndim} with {count} packed components")
    return t.unbind(-3)


def flash_attn_qkvpacked_func(qkv, *args, **kwargs):
    return flash_attn_func(*_unpack(qkv, 5, 3), *args, **kwargs)


def flash_attn_kvpacked_func(q, kv, *args, **kwargs):
    return flash_attn_func(q, *_unpack(kv, 5, 2), *args, **kwargs)


def _ints(t):
    if not isinstance(t, torch.Tensor) or t.ndim != 1 or t.dtype != torch.int32:
        raise Unsupported("Expected a one-dimensional int32 length or index vector")
    # Only metadata crosses to the host. No attention tensors are moved.
    return t.tolist()


def _offsets(t, total, maximum):
    offsets = _ints(t)
    if (len(offsets) < 2 or offsets[0] != 0 or (total is not None and offsets[-1] != total) or
            type(maximum) is not int or any(not 0 <= b-a <= maximum for a,b in zip(offsets, offsets[1:]))):
        raise Unsupported("Invalid cumulative lengths, endpoints or maximum sequence length")
    return offsets


def _slope(slopes, i):
    return slopes[i] if slopes is not None and slopes.ndim == 2 else slopes


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                           dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1),
                           softcap=0.0, alibi_slopes=None, deterministic=False,
                           return_attn_probs=False, block_table=None):
    if block_table is not None:
        if q.ndim!=3 or k.ndim!=4 or v.shape!=k.shape:
            raise Unsupported("Expected token-major queries and matching paged KV tensors")
        _heads(q[None],k[:1],v[:1])
        qs=_offsets(cu_seqlens_q,len(q),max_seqlen_q)
        ks=_offsets(cu_seqlens_k,None,max_seqlen_k)
        if len(qs)!=len(ks):
            raise Unsupported("Mismatched batch counts")
        sizes=[b-a for a,b in zip(ks,ks[1:])]
        rows=cache_pages.pages(block_table,k,sizes)
        _options(q,dropout_p,softmax_scale,window_size,softcap,alibi_slopes,return_attn_probs,len(rows))
        outputs=[]
        for i,(row,n) in enumerate(zip(rows,sizes)):
            query=q[None,qs[i]:qs[i+1]]
            keys=cache_pages.read(k,row,n)
            values=cache_pages.read(v,row,n)
            outputs.append(flash_attn_func(query,keys[None],values[None],dropout_p,softmax_scale,causal,
                window_size,softcap,_slope(alibi_slopes,i),deterministic)[0])
        record('flash_attn_varlen/paged')
        return torch.cat(outputs)
    _heads(q[None], k[None], v[None])
    qs = _offsets(cu_seqlens_q, len(q), max_seqlen_q)
    ks = (qs if cu_seqlens_k is cu_seqlens_q and len(q) == len(k) and
          type(max_seqlen_k) is int and max_seqlen_k == max_seqlen_q
          else _offsets(cu_seqlens_k, len(k), max_seqlen_k))
    if len(qs) != len(ks):
        raise Unsupported("Mismatched batch counts")
    _options(q, dropout_p, softmax_scale, window_size, softcap, alibi_slopes, return_attn_probs, len(qs)-1)
    # Adjacent uniform batches can be viewed directly, including packed QKV.
    # Preserve segment boundaries without a padded sequence or a global mask.
    batch = len(qs) - 1
    if (len(q) and len(k) and all(qs[i+1]-qs[i] == qs[1] and ks[i+1]-ks[i] == ks[1]
                                 for i in range(batch))):
        dense = [t.unflatten(0, (batch, n)) for t,n in ((q,qs[1]),(k,ks[1]),(v,ks[1]))]
        y = flash_attn_func(*dense, dropout_p, softmax_scale, causal, window_size,
                            softcap, alibi_slopes, deterministic)
        record("flash_attn_varlen/uniform")
        return y.flatten(0, 1)
    parts = []
    for i in range(len(qs)-1):
        qr, kr = slice(qs[i], qs[i+1]), slice(ks[i], ks[i+1])
        y = flash_attn_func(q[None, qr], k[None, kr], v[None, kr], dropout_p, softmax_scale,
                            causal, window_size, softcap, _slope(alibi_slopes, i), deterministic)
        parts.append(y[0])
    record("flash_attn_varlen/segments")
    return torch.cat(parts)


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen, *args, **kwargs):
    return flash_attn_varlen_func(*_unpack(qkv, 4, 3), cu_seqlens, cu_seqlens,
                                  max_seqlen, max_seqlen, *args, **kwargs)


def flash_attn_varlen_kvpacked_func(q, kv, cu_seqlens_q, cu_seqlens_k,
                                    max_seqlen_q, max_seqlen_k, *args, **kwargs):
    return flash_attn_varlen_func(q, *_unpack(kv, 4, 2), cu_seqlens_q, cu_seqlens_k,
                                  max_seqlen_q, max_seqlen_k, *args, **kwargs)


def flash_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, rotary_cos=None,
                            rotary_sin=None, cache_seqlens=None, cache_batch_idx=None,
                            cache_leftpad=None, block_table=None, softmax_scale=None,
                            causal=False, window_size=(-1, -1), softcap=0.0,
                            rotary_interleaved=True, alibi_slopes=None, num_splits=0,
                            return_softmax_lse=False):
    from ._compiler_state import enabled
    can_compile=enabled() and q.is_mps
    compiled=can_compile and (return_softmax_lse is True or cache_leftpad is not None)
    if torch.is_grad_enabled():
        raise Unsupported("KV cache mutation is inference only")
    if ((block_table is not None and cache_batch_idx is not None)
            or num_splits or (return_softmax_lse and not compiled) or (k is None) != (v is None)):
        raise Unsupported("Unsupported cache page remapping, split, LSE or incomplete KV pair")
    if q.ndim != 4 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise Unsupported("Expected BTHD queries and matching caches")
    b, capacity = k_cache.shape[:2]
    _heads(q[:1], k_cache[:1], v_cache[:1])
    _options(q, 0., softmax_scale, window_size, softcap, alibi_slopes, False, len(q))
    if k is not None:
        _heads(q, k, v)
        if k.shape[2:] != k_cache.shape[2:] or cache_seqlens is None:
            raise Unsupported("Cache updates require matching KV heads and explicit lengths")
        ptr = lambda t: t.untyped_storage().data_ptr()
        # Preserve the established output-only kernels for independent dense
        # buffers. Shared or strided appends need the physical cache reader.
        shared=ptr(k_cache)==ptr(v_cache)
        if can_compile and (shared or not k_cache.is_contiguous() or not v_cache.is_contiguous()):
            compiled=True
        safe=cache_pages.writable if compiled else torch.Tensor.is_contiguous
        if (not safe(k_cache) or not safe(v_cache) or
                (shared and not (compiled and cache_pages.disjoint_planes(k_cache,v_cache))) or
                any(ptr(x) in (ptr(k_cache), ptr(v_cache)) for x in (q,k,v))):
            raise Unsupported("Cache updates require nonoverlapping, independent storage")
    paged=block_table is not None
    if paged and cache_seqlens is None:
        raise Unsupported("Paged caches require explicit lengths")
    rows = list(range(len(q))) if cache_batch_idx is None else _ints(cache_batch_idx)
    if cache_seqlens is None:
        cache_seqlens = capacity
    sizes = [cache_seqlens]*len(q) if type(cache_seqlens) is int else _ints(cache_seqlens)
    added = 0 if k is None else k.shape[1]
    if len(sizes)!=len(q):
        raise Unsupported("Expected one length per query batch")
    pads = [0] * len(q) if cache_leftpad is None else _ints(cache_leftpad)
    if (len(pads) != len(q) or (cache_leftpad is not None and cache_leftpad.device != q.device)
            or any(not 0 <= pad <= n for pad, n in zip(pads, sizes))):
        raise Unsupported("Expected one valid left padding count per cache request")
    if paged:
        rows=cache_pages.pages(block_table,k_cache,sizes,added)
    elif (len(rows) != len(q) or any(not 0 <= r < b for r in rows) or
            (k is not None and len(set(rows)) != len(rows)) or
            any(not 0 <= n <= capacity-added for n in sizes)):
        raise Unsupported("Invalid cache indices, lengths or capacity")
    if rotary_cos is not None or rotary_sin is not None:
        if (q.is_mps and not compiled and not paged and not any(pads) and k is not None and rows==[0]
                and tuple(window_size)==(-1,-1) and not softcap and alibi_slopes is None):
            from .tiled import append_rotary
            cache_pages.validate_rotation(q,k,rotary_cos,rotary_sin,sizes,rotary_interleaved,causal)
            result=append_rotary(q,k,v,k_cache,v_cache,rotary_cos,rotary_sin,
                                 sizes[0],rotary_interleaved,softmax_scale)
            if result is not None:
                return result
        q,k=cache_pages.rotate(q,k,rotary_cos,rotary_sin,sizes,rotary_interleaved,
                              causal or tuple(window_size)!=(-1,-1),compiled=compiled)
    # Stage all results before committing any append, including for a reordered batch.
    outputs = []
    normalizers = []
    for i, (r, n) in enumerate(zip(rows, sizes)):
        pad = pads[i]
        if n == pad and not added and cache_leftpad is not None:
            outputs.append(torch.zeros_like(q[i:i+1]))
            if compiled:
                normalizers.append(torch.full((1, q.size(2), q.size(1)), float("-inf"),
                                              dtype=torch.float32, device=q.device))
            continue
        if compiled:
            from .compiler.attention import physical_cache
            pending=(k[i],v[i]) if k is not None else (None,None)
            direct=physical_cache(q[i:i+1],k_cache,v_cache,r,n,*pending,softmax_scale,causal,
                                  window_size,softcap,_slope(alibi_slopes,i),leftpad=pad)
            if direct is not None:
                outputs.append(direct[0])
                normalizers.append(direct[1])
                continue
        keys, vals = cache_pages.read(k_cache,r,n)[pad:], cache_pages.read(v_cache,r,n)[pad:]
        if k is not None:
            keys, vals = torch.cat((keys, k[i])), torch.cat((vals, v[i]))
        if compiled:
            from .compiler.attention import cache_attention
            value,lse=cache_attention(q[i:i+1],keys[None],vals[None],softmax_scale,causal,
                                      window_size,softcap,_slope(alibi_slopes,i))
            outputs.append(value)
            normalizers.append(lse)
            continue
        outputs.append(flash_attn_func(q[i:i+1], keys[None], vals[None], softmax_scale=softmax_scale,
                       causal=causal, window_size=window_size, softcap=softcap,
                       alibi_slopes=_slope(alibi_slopes, i)))
    result = torch.cat(outputs)
    if compiled and return_softmax_lse:
        result=result,torch.cat(normalizers)
        record("flash_attn_kvcache/compiled_lse")
    if k is not None:
        for i, (r, n) in enumerate(zip(rows, sizes)):
            cache_pages.write(k_cache,r,n,k[i])
            cache_pages.write(v_cache,r,n,v[i])
    record("flash_attn_kvcache/paged" if paged else "flash_attn_kvcache/contiguous")
    return result


def block_sparse_attention(q,k,v,indptr,indices,block_size,*,causal=False):
    """BTHD attention with one CSR list of KV block indices per batch/query tile."""
    _heads(q,k,v)
    check_inference("block_sparse_attention",q)
    if (type(block_size) is not int or not 0<block_size<=256 or type(causal) is not bool
            or indptr.device!=q.device or indices.device!=q.device):
        raise Unsupported("Expected bounded query tiles and matching int32 CSR metadata")
    batch,tokens,heads,d=q.shape
    blocks=(tokens+block_size-1)//block_size
    cols=_ints(indices)
    ptr=_offsets(indptr,len(cols),(k.size(1)+block_size-1)//block_size)
    if len(ptr)!=batch*blocks+1 or any(c<0 or c*block_size>=k.size(1) for c in cols):
        raise Unsupported("Invalid sparse row count or key block index")
    if any(len(set(cols[a:b]))!=b-a for a,b in zip(ptr,ptr[1:])):
        raise Unsupported("A sparse query tile cannot repeat a key block")
    if q.is_mps and block_size%16==0 and q.dtype!=torch.float32:
        from .tiled import preferred
        out=preferred(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),
                      window=(-1,0 if causal else -1),csr=(ptr,cols,block_size))
        if out is not None:
            record("attention/block_sparse")
            return out.transpose(1,2).contiguous()
    result=torch.zeros_like(q)
    for i,(start,end) in enumerate(zip(ptr,ptr[1:])):
        if start==end:
            continue
        seq,tile=divmod(i,blocks)
        row=cols[start:end]
        pos=tile*block_size
        query=q[seq:seq+1,pos:pos+block_size]
        def gather(x):
            return torch.cat([x[seq:seq+1,c*block_size:(c+1)*block_size] for c in row],1)
        selected=gather(k)
        # Removing a shared per-head offset preserves softmax and reduces
        # cancellation when a projection contains a large key bias.
        if selected.dtype==torch.float32:
            selected=selected-selected.mean(1,keepdim=True)
        keys,values=_expand(query,selected,gather(v))
        mask=None
        if causal:
            logical=torch.cat([torch.arange(c*block_size,min((c+1)*block_size,k.size(1)),device=q.device)
                               for c in row])
            centers=torch.arange(pos,pos+query.size(1),device=q.device)+k.size(1)-tokens
            mask=logical[None,:]<=centers[:,None]
            live=mask.any(-1)
            mask=mask | ~live[:,None]
        y=inference_sdpa(query.transpose(1,2),keys.transpose(1,2),values.transpose(1,2),
                         attn_mask=mask,is_causal=False,scale=None).transpose(1,2)
        if causal:
            y=y.masked_fill(~live[None,:,None,None],0)
        result[seq:seq+1,pos:pos+block_size]=y
    record("attention/block_sparse")
    return result
