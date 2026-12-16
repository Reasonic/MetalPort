"""Checked, single-request FlashInfer attention over caller-owned KV tensors."""
import math
from functools import lru_cache
from pathlib import Path

import torch

from .attention import flash_attn_func
from .infer_paged import BatchDecodeWithPagedKVCacheWrapper, BatchPrefillWithPagedKVCacheWrapper
from .runtime import Unsupported, check_inference, record


def packbits(x, bitorder='big'):
    """Pack a flat binary mask, padding the final byte with zero bits."""
    if (not isinstance(x, torch.Tensor) or x.ndim != 1 or x.layout != torch.strided
            or x.device.type not in ('cpu','mps','cuda') or x.dtype != torch.bool
            or bitorder not in ('little','big')):
        raise Unsupported("Expected a flat boolean mask and big or little bit order")
    check_inference('flashinfer/packbits', x)
    if x.numel() == 0:
        return x.to(torch.uint8)
    powers = torch.arange(8, device=x.device, dtype=torch.int32)
    if bitorder == 'big':
        powers = 7 - powers
    values = torch.nn.functional.pad(x.to(torch.int32), (0, -len(x) % 8)).reshape(-1, 8)
    result = (values << powers).sum(-1, dtype=torch.int32).to(torch.uint8)
    record('flashinfer/packbits')
    return result


@lru_cache(maxsize=1)
def _segment_kernel():
    return torch.mps.compile_shader(Path(__file__).with_name('segment_pack.metal').read_text()).pack_segments


def segment_packbits(x, indptr, bitorder='big'):
    """Start each boolean segment at a byte boundary. Return data and int32 byte offsets."""
    if (not isinstance(x,torch.Tensor) or x.ndim!=1 or x.layout!=torch.strided
            or x.device.type not in ('cpu','mps') or x.dtype!=torch.bool or x.numel()>=2**31
            or not isinstance(indptr,torch.Tensor) or indptr.ndim!=1 or indptr.layout!=torch.strided
            or indptr.device!=x.device or indptr.dtype not in (torch.int32,torch.int64)
            or not 1<=len(indptr)<=65537 or type(bitorder) is not str or bitorder not in ('little','big')):
        raise Unsupported("Expected a flat boolean mask and colocated int32 or int64 segment boundaries")
    check_inference('flashinfer/segment_packbits',x)
    edges=indptr.tolist()
    if edges[0]!=0 or edges[-1]!=len(x) or any(a>b for a,b in zip(edges,edges[1:])):
        raise Unsupported("Expected ordered segment boundaries spanning the mask")
    offsets=[0]
    for a,b in zip(edges,edges[1:]):
        offsets.append(offsets[-1]+(b-a+7)//8)
    ptr=torch.tensor(offsets,dtype=torch.int32,device=x.device)
    if not offsets[-1]:
        y=x.to(torch.uint8)
    elif x.is_mps:
        from .spatial import _base
        # Snapshot checked metadata. Reading the original indptr again could
        # change the bounds of a kernel after the output allocation.
        src=torch.tensor(edges,dtype=torch.int32,device=x.device)
        y=torch.empty(offsets[-1],dtype=torch.uint8,device=x.device)
        _segment_kernel()(_base(x.contiguous()),src,ptr,y,len(edges)-1,
                          int(bitorder=='little'),threads=len(y))
        record('flashinfer/segment_packbits_metal')
    else:
        y=torch.cat([packbits(x[a:b],bitorder) for a,b in zip(edges,edges[1:]) if a<b])
    record('flashinfer/segment_packbits')
    return y,ptr


def _mask_rows(mask, start, end, n):
    if mask is None or mask.dtype == torch.bool:
        return None if mask is None else mask[start:end]
    # Rows are concatenated before packing. A tile can start partway through a byte.
    first, last = start * n, end * n
    data = mask[first // 8:(last+7) // 8].to(torch.int32)
    shifts = torch.arange(8, device=mask.device, dtype=torch.int32)
    bits = ((data[:, None] >> shifts) & 1).bool().flatten()
    return bits.narrow(0, first % 8, last-first).reshape(end-start, n)


def _rotate(x, start, scale, theta):
    width = x.shape[-1]
    if width % 2:
        raise Unsupported("Llama rotary encoding requires even head width")
    freq = torch.arange(0, width, 2, device=x.device, dtype=torch.float32)
    pos = torch.arange(start, start + len(x), device=x.device, dtype=torch.float32)
    phase = (pos[:, None] / scale) * torch.pow(theta, -freq / width)
    c, s = phase.cos()[:, None], phase.sin()[:, None]
    a, b = x.float().chunk(2, -1)
    return torch.cat((a*c - b*s, a*s + b*c), -1)


def _slopes(heads, device):
    power=1 << (heads.bit_length()-1)
    first=[2.**(-8*i/power) for i in range(1,power+1)]
    tail=[2.**(-4*(2*i+1)/power) for i in range(heads-power)]
    return torch.tensor(first+tail,dtype=torch.float32,device=device)


@lru_cache(maxsize=1)
def _bias_kernel():
    source=Path(__file__).with_suffix('.metal').read_text()
    return torch.mps.compile_shader('#define T float\n'+source).capped_bias


def _grouped(q, k, v, causal, mask, window, scale, cap, return_lse, alibi=False):
    # Fuse time and query groups into the row axis. Never replicate the cache.
    m, h, d = q.shape
    n, g, e = v.shape
    tile = max(1, min(m, (4 << 20) // (n*h)))
    keys = k.permute(1, 2, 0).float()
    values = v.transpose(0, 1).float()
    chunks = []
    normalizers = []
    if alibi:
        slopes=_slopes(h,q.device)
        # The row constant cancels in softmax. Restore it only in the
        # returned normalizer. This avoids a [heads, queries, keys] bias.
        if not cap:
            bias=slopes[:,None,None]*torch.arange(n,device=q.device,dtype=torch.float32)
        record('flashinfer/alibi')
    for start in range(0, m, tile):
        end = min(m, start+tile)
        x = q[start:end].transpose(0, 1).reshape(g, -1, d).float()
        scores = torch.bmm(x, keys).reshape(h, end-start, n)
        if alibi and cap:
            # The row constant cannot be moved outside nonlinear soft capping.
            if scores.is_mps and max(n,m,scores.numel())<2**31 and scores.is_contiguous() and not scores.storage_offset():
                _bias_kernel()(scores,slopes,end-start,n,start,float(scale),float(cap),float(scale/cap),
                               threads=scores.numel())
                record('flashinfer/capped_bias_metal')
            else:
                delta=torch.arange(n,device=q.device)-torch.arange(start,end,device=q.device)[:,None]
                scores=cap*torch.tanh((scores*scale+slopes[:,None,None]*delta)*(scale/cap))
        else:
            scores = scores * scale
            if alibi:
                scores.add_(bias)
            if cap:
                scores = cap * torch.tanh(scores / cap)
        valid = _mask_rows(mask, start, end, n)
        if window >= 0 or causal:
            row = torch.arange(start, end, device=q.device)[:, None] + n - m
            col = torch.arange(n, device=q.device)
            if causal:
                valid = col <= row
            if window >= 0:
                left = col >= row - window
                valid = left if valid is None else valid & left
        if valid is None:
            probs = scores.softmax(-1)
        else:
            live = valid.any(-1, keepdim=True)
            scores = scores.masked_fill(~valid, -torch.inf).masked_fill(~live, 0.)
            probs = scores.softmax(-1).masked_fill(~live, 0.)
        if return_lse:
            # FlashInfer's cascade state is in base two. Fully masked rows
            # carry zero mass even though the safe softmax input was zero.
            norm = torch.logsumexp(scores, -1)
            if alibi and not cap:
                pos=torch.arange(start,end,device=q.device,dtype=torch.float32)
                norm=norm-slopes[:,None]*pos
            norm=norm/math.log(2)
            if valid is not None:
                norm = norm.masked_fill(~live.squeeze(-1), -torch.inf)
            normalizers.append(norm.T)
        out = torch.bmm(probs.reshape(g, -1, n), values)
        chunks.append(out.reshape(h, end-start, e).transpose(0, 1))
    return (torch.cat(chunks).contiguous(),
            torch.cat(normalizers).contiguous() if return_lse else None)


def _single(q, k, v, decode, layout, position, window, cap, scale, rope_scale, theta,
            causal=False, mask=None, packed=None, return_lse=False):
    if (not all(isinstance(t, torch.Tensor) and t.layout == torch.strided for t in (q,k,v))
            or q.ndim != (2 if decode else 3) or k.ndim != 3 or v.ndim != 3
            or q.device.type not in ('cpu','mps','cuda')
            or q.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            or any(t.dtype != q.dtype or t.device != q.device for t in (k,v))):
        raise Unsupported("Expected Q and KV tensors on one device with a common floating dtype")
    name = 'flashinfer/decode' if decode else 'flashinfer/prefill'
    check_inference(name, q)
    if layout not in ('NHD', 'HND') or position not in ('NONE','ROPE_LLAMA','ALIBI'):
        raise Unsupported("Expected NHD or HND with NONE, ROPE_LLAMA or ALIBI")
    if decode:
        q = q[None]
    if layout == 'HND':
        k, v = k.transpose(0, 1), v.transpose(0, 1)
    if (min(*q.shape, *k.shape, *v.shape) < 1
            or k.shape[:2] != v.shape[:2] or q.size(1) % k.size(1) or q.size(2) != k.size(2)):
        raise Unsupported("Incompatible lengths, heads or head dimensions")
    if packed is not None:
        if (not isinstance(packed, torch.Tensor) or packed.dtype != torch.uint8
                or packed.layout != torch.strided or packed.device != q.device
                or packed.shape != ((len(q)*len(k)+7)//8,)):
            raise Unsupported("Expected one flat packed uint8 mask covering every query and key")
        mask = packed
    elif mask is not None and (not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool
                             or mask.layout != torch.strided or mask.device != q.device
                             or mask.shape != (len(q),len(k))):
        raise Unsupported("Expected a boolean [query, key] mask on the input device")
    cap = 0. if cap is None else cap
    scale = q.size(-1)**-.5 if scale is None else scale
    rope_scale = 1. if rope_scale is None else rope_scale
    theta = 10000. if theta is None else theta
    if (type(return_lse) is not bool or type(causal) is not bool or type(window) is not int or not -1 <= window < 2**31
            or any(type(x) not in (int,float) or not math.isfinite(x)
                   for x in (cap, scale, rope_scale, theta))
            or cap < 0 or rope_scale <= 0 or theta <= 0):
        raise Unsupported("Invalid attention window, flag, cap, scale or rotary parameters")
    if position=='ALIBI' and cap and (not 1e-37<=cap<=3.4e38 or max(abs(scale),abs(scale/cap))>3.4e38):
        raise Unsupported("Expected representable FP32 ALiBi cap parameters")
    # Unpositioned cross-attention has independent query and context lengths.
    # Suffix positions, in contrast, must be present in the cache.
    if len(q) > len(k) and (causal and mask is None or window >= 0 or position != 'NONE'):
        raise Unsupported("Position-dependent queries must fit in the KV sequence")
    dtype = q.dtype
    with torch.autocast(q.device.type, enabled=False):
        if position == 'ROPE_LLAMA':
            q = _rotate(q, len(k)-len(q), rope_scale, theta)
            k = _rotate(k, 0, rope_scale, theta)
            v = v.float()
        if position!='ALIBI' and not return_lse and mask is None and q.size(-1) == v.size(-1) and not (decode and q.size(1) != k.size(1)):
            out = flash_attn_func(q[None], k[None], v[None], softmax_scale=scale, causal=causal,
                                  window_size=(window,-1), softcap=cap)[0]
        else:
            out, lse = _grouped(q, k, v, causal and mask is None, mask, window, scale, cap, return_lse,
                                alibi=position=='ALIBI')
            record('flashinfer/grouped_fp32')
        out = out.to(dtype)
    record(name)
    if return_lse:
        record('flashinfer/lse')
        return (out[0], lse[0]) if decode else (out, lse)
    return out[0] if decode else out


def single_prefill_with_kv_cache(q, k, v, scale_q=None, scale_k=None, scale_v=None, o_dtype=None,
                                 custom_mask=None, packed_custom_mask=None, causal=False, kv_layout='NHD',
                                 pos_encoding_mode='NONE', use_fp16_qk_reduction=False, sm_scale=None,
                                 window_left=-1, logits_soft_cap=None, rope_scale=None, rope_theta=None,
                                 backend='auto', return_lse=False, kv_cache_sf=None, k_scale=None, v_scale=None):
    if (any(x is not None for x in (scale_q, scale_k, scale_v, o_dtype,
                                     kv_cache_sf, k_scale, v_scale))
            or backend != 'auto' or use_fp16_qk_reduction is not False):
        raise Unsupported("Expected unquantized single prefill with automatic backend")
    return _single(q, k, v, False, kv_layout, pos_encoding_mode, window_left, logits_soft_cap,
                   sm_scale, rope_scale, rope_theta, causal, custom_mask, packed_custom_mask, return_lse)


def single_decode_with_kv_cache(q, k, v, kv_layout='NHD', pos_encoding_mode='NONE',
                                use_tensor_cores=False, q_scale=None, k_scale=None, v_scale=None,
                                window_left=-1, logits_soft_cap=None, sm_scale=None,
                                rope_scale=None, rope_theta=None, return_lse=False):
    if (any(x is not None for x in (q_scale,k_scale,v_scale))
            or use_tensor_cores is not False):
        raise Unsupported("Expected unquantized single decode with automatic backend")
    return _single(q, k, v, True, kv_layout, pos_encoding_mode, window_left, logits_soft_cap,
                   sm_scale, rope_scale, rope_theta, return_lse=return_lse)


def _state(v, s, rank):
    if (not isinstance(v, torch.Tensor) or not isinstance(s, torch.Tensor)
            or v.ndim != rank or min(v.shape) < 1 or v.shape[:-1] != s.shape
            or v.dtype not in (torch.float16, torch.float32, torch.bfloat16)
            or s.dtype != torch.float32 or s.device != v.device
            or v.device.type not in ('cpu','mps','cuda')
            or v.layout != torch.strided or s.layout != torch.strided):
        raise Unsupported("Expected attention values and matching FP32 log2 normalizers")
    check_inference('flashinfer/cascade', v)


def _merge(v, s):
    # Subtract the maximum before exponentiation. Keep an empty union
    # neutral for later merges instead of subtracting two negative infinities.
    peak = s.amax(dim=1, keepdim=True)
    empty = peak == -torch.inf
    peak = peak.masked_fill(empty, 0.)
    mass = torch.exp2(s - peak)
    total = mass.sum(1, keepdim=True).masked_fill(empty, 1.)
    weights = (mass / total).unsqueeze(-1)
    value = (v.float().masked_fill((s == -torch.inf).unsqueeze(-1), 0.) * weights).sum(1)
    normalizer = (peak + torch.log2(total)).masked_fill(empty, -torch.inf)
    record('flashinfer/cascade')
    return value.to(v.dtype), normalizer.squeeze(1)


def merge_states(v, s):
    """Reduce the segment dimension of [tokens, segments, heads, width]."""
    _state(v, s, 4)
    return _merge(v, s)


@lru_cache(maxsize=3)
def _pair_kernel(dtype):
    scalar = {torch.float32:'float', torch.float16:'half', torch.bfloat16:'bfloat'}[dtype]
    src = Path(__file__).with_suffix('.metal').read_text()
    return torch.mps.compile_shader(f'#define T {scalar}\n' + src).combine


def merge_state(v_a, s_a, v_b, s_b):
    _state(v_a, s_a, 3)
    _state(v_b, s_b, 3)
    if v_a.shape != v_b.shape or v_a.device != v_b.device or v_a.dtype != v_b.dtype:
        raise Unsupported("Expected matching segment shapes, devices and precision")
    if (v_a.is_mps and v_a.numel() < 2**31 and hasattr(torch.mps, 'compile_shader')
            and all(t.is_contiguous() and not t.storage_offset() and not t.is_neg()
                    for t in (v_a, s_a, v_b, s_b))):
        value, state = torch.empty_like(v_a), torch.empty_like(s_a)
        _pair_kernel(v_a.dtype)(v_a, s_a, v_b, s_b, value, state, v_a.shape[-1], threads=v_a.numel())
        record('flashinfer/cascade')
        record('flashinfer/metal_pair')
        return value, state
    return _merge(torch.stack((v_a, v_b), 1), torch.stack((s_a, s_b), 1))


def merge_state_in_place(v, s, v_other, s_other, mask=None):
    _state(v, s, 3)
    _state(v_other, s_other, 3)
    if mask is not None and (not isinstance(mask, torch.Tensor) or mask.device != v.device
                             or mask.layout != torch.strided or mask.shape != (len(v),)
                             or mask.dtype != torch.bool):
        raise Unsupported("Expected one boolean merge flag per token")
    sources = (v_other, s_other) if mask is None else (v_other, s_other, mask)
    destinations = {t.untyped_storage().data_ptr() for t in (v, s)}
    if (not v.is_contiguous() or not s.is_contiguous() or v.is_neg() or s.is_neg()
            or len(destinations) != 2
            or any(t.untyped_storage().data_ptr() in destinations for t in sources)):
        raise Unsupported("Expected independent contiguous cascade destinations")
    values, scores = merge_state(v, s, v_other, s_other)
    if mask is not None:
        values = torch.where(mask[:,None,None], values, v)
        scores = torch.where(mask[:,None], scores, s)
    v.copy_(values)
    s.copy_(scores)
    record('flashinfer/cascade_in_place')
