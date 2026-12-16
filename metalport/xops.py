"""xFormers inference subset with dense, grouped and segmented attention."""
import math
from types import SimpleNamespace
import torch
from torch.nn import functional as F

from .audit import _X_BIASES
from .attention import inference_sdpa
from .runtime import Adapter, Unsupported, dispatch


class LowerTriangularMask:
    """Upper-left causal mask. Other bias implementations need their own rules."""


class LowerTriangularFromBottomRightMask:
    """Align the last query to the last key."""
    window = None

    def to(self, device):
        return self

    def make_local_attention(self, window_size):
        return LowerTriangularFromBottomRightLocalAttentionMask(window_size)


class LowerTriangularFromBottomRightLocalAttentionMask(LowerTriangularFromBottomRightMask):
    def __init__(self, window_size):
        if type(window_size) is not int or window_size < 1:
            raise Unsupported("Expected a positive causal window")
        self.window = window_size


def _lengths(values):
    if isinstance(values, torch.Tensor):
        values = values.tolist()
    if not values or any(type(n) is not int or n < 1 for n in values):
        raise Unsupported("Expected positive integer block lengths")
    return tuple(values)


class BlockDiagonalMask:
    """Keep segment metadata on the host and never build a global pairwise mask."""
    _alignment = None

    def __init__(self, q, k, *, padding=None, batches=None, window=None):
        self.q, self.k = _lengths(q), _lengths(k)
        if len(self.q) != len(self.k):
            raise Unsupported("Expected paired query and key blocks")
        if padding is not None and (type(padding) is not int or padding < max(self.k)):
            raise Unsupported("Invalid key padding")
        if window is not None and (type(window) is not int or window < 1):
            raise Unsupported("Invalid local attention window")
        for nq,nk in zip(self.q,self.k):
            if self._alignment == "right" and nq > nk:
                raise Unsupported("Bottom-right blocks require at least as many keys as queries")
            if self._alignment == "left" and window is not None and nq - nk >= window:
                raise Unsupported("Local block contains an empty query row")
        self.padding = padding
        self.batches = batches
        self.window = window

    @classmethod
    def from_seqlens(cls, q_seqlen, kv_seqlen=None, *, device=None):
        return cls(q_seqlen, q_seqlen if kv_seqlen is None else kv_seqlen)

    @classmethod
    def from_tensor_list(cls, tensors):
        if not tensors or any(t.ndim < 2 or not t.shape[0] or t.shape[2:] != tensors[0].shape[2:]
                              or t.device != tensors[0].device or t.dtype != tensors[0].dtype for t in tensors):
            raise Unsupported("Expected compatible batch-first tensors")
        lengths = tuple(x.shape[1] for x in tensors for _ in range(len(x)))
        mask = cls(lengths, lengths, batches=tuple(map(len,tensors)))
        return mask, torch.cat([t.flatten(0,1) for t in tensors], dim=0).unsqueeze(0)

    def to(self, device):
        return self

    @classmethod
    def from_tensor_lists_qkv(cls, tensors_q, tensors_k, tensors_v=None):
        qs, q = BlockDiagonalMask.from_tensor_list(tensors_q)
        ks, k = BlockDiagonalMask.from_tensor_list(tensors_k)
        if qs.batches != ks.batches:
            raise Unsupported("Each paired query/key block must have matching batch size")
        v = None
        if tensors_v is not None:
            vs, v = BlockDiagonalMask.from_tensor_list(tensors_v)
            if vs.batches != ks.batches or vs.q != ks.q:
                raise Unsupported("Mismatched key/value blocks")
        return cls(qs.q, ks.q, batches=qs.batches), q, k, v

    def _split(self, tensor, lengths):
        if tensor.ndim < 2 or tuple(tensor.shape[:2]) != (1, sum(lengths)):
            raise Unsupported("Output does not match packed sequence lengths")
        if self.batches is None:
            return list(tensor.split(lengths, dim=1))
        start = 0
        parts = []
        for batch in self.batches:
            end = start + batch
            parts.append(sum(lengths[start:end]))
            start = end
        return [part.reshape(batch, -1, *part.shape[2:])
                for batch,part in zip(self.batches,tensor.split(parts, dim=1))]

    def split(self, tensor):
        if self.q != self.k or self.padding is not None:
            raise Unsupported("Use split_queries or split_kv for asymmetric blocks")
        return self.split_queries(tensor)

    def split_queries(self, tensor):
        return self._split(tensor, self.q)

    def split_kv(self, tensor):
        return self._split(tensor, self.k if self.padding is None else (self.padding,)*len(self.k))

    def _causal(self, cls, window=None):
        return cls(self.q, self.k, padding=self.padding, batches=self.batches, window=window)

    def make_causal(self):
        return self._causal(BlockDiagonalCausalMask)

    def make_causal_from_bottomright(self):
        return self._causal(BlockDiagonalCausalFromBottomRightMask)

    def make_local_attention(self, window_size):
        return self._causal(BlockDiagonalCausalMask, window_size)

    def make_local_attention_from_bottomright(self, window_size):
        return self._causal(BlockDiagonalCausalFromBottomRightMask, window_size)


class BlockDiagonalCausalMask(BlockDiagonalMask):
    _alignment = "left"


class BlockDiagonalCausalFromBottomRightMask(BlockDiagonalMask):
    _alignment = "right"


class BlockDiagonalPaddedKeysMask(BlockDiagonalMask):
    @classmethod
    def from_seqlens(cls, q_seqlen, kv_padding, kv_seqlen, causal_diagonal=None, *, device=None):
        if causal_diagonal is not None:
            raise Unsupported("Explicit diagonal offsets are not supported")
        return cls(q_seqlen, kv_seqlen, padding=kv_padding)


class BlockDiagonalCausalWithOffsetPaddedKeysMask(BlockDiagonalPaddedKeysMask):
    _alignment = "right"


def _segment(q, k, v, alignment, window, scale):
    if alignment is None or (window is None and (alignment == "left" or q.shape[1] == k.shape[1])):
        return _attention(q,k,v,None,alignment is not None,scale)
    nq,nk = q.shape[1],k.shape[1]
    if alignment == "right" and nq > nk:
        raise Unsupported("Bottom-right bias would leave empty rows")
    offset = nk - nq if alignment == "right" else 0
    # Clip each K/V range to the visible keys for that tile.
    rows = []
    for i in range(0,nq,512):
        end = min(nq,i+512)
        start_k = max(0,i+offset-window+1) if window else 0
        end_k = min(nk,end+offset)
        delta = (torch.arange(i,end,device=q.device)[:,None] + offset
                 - torch.arange(start_k,end_k,device=q.device))
        visible = delta >= 0
        if window:
            visible = visible & (delta < window)
        rows.append(_attention(q[:,i:end],k[:,start_k:end_k],v[:,start_k:end_k],
                               visible[None],False,scale))
    return torch.cat(rows,dim=1)


def _blocks(q, k, v, bias, scale):
    total = sum(bias.k) if bias.padding is None else len(bias.k)*bias.padding
    if q.shape[:2] != (1,sum(bias.q)) or k.shape[1] != total:
        raise Unsupported("Packed block lengths must cover the input exactly")
    if len(set(bias.q)) == len(set(bias.k)) == 1:
        b = len(bias.q)
        tensors = [t.reshape(b,-1,*t.shape[2:])[:,:n] for t,n in
                   ((q,bias.q[0]), (k,bias.k[0]), (v,bias.k[0]))]
        out = _segment(*tensors,bias._alignment,bias.window,scale)
        return out.flatten(0,1).unsqueeze(0)
    a = b = 0
    parts = []
    for nq,nk in zip(bias.q,bias.k):
        parts.append(_segment(q[:,a:a+nq], k[:,b:b+nk], v[:,b:b+nk],
                              bias._alignment, bias.window, scale))
        a += nq
        b += bias.padding or nk
    return torch.cat(parts,dim=1)


def unbind(x, dim=0):
    return torch.unbind(x, dim)


def _attention(q, k, v, mask, causal, scale):
    flat = q.ndim == 3
    if flat:
        q, k, v = (t.unsqueeze(2) for t in (q, k, v))
        if mask is not None:
            mask = mask.unsqueeze(1)
    # PyTorch 2.9.1 MPS SDPA allocates query width even for a different
    # value width. Zero-extension preserves dot products and value channels.
    width, value_width = q.shape[-1], v.shape[-1]
    if q.device.type == "mps" and width != value_width:
        if width > value_width:
            v = F.pad(v, (0, width - value_width))
        else:
            if scale is None:
                scale = width ** -0.5
            q = F.pad(q, (0, value_width - width))
            k = F.pad(k, (0, value_width - width))
    y = inference_sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                       attn_mask=mask, is_causal=causal, scale=scale)
    if q.device.type == "mps" and width > value_width:
        y = y[..., :value_width]
    y = y.transpose(1, 2).contiguous()
    return y.squeeze(2) if flat else y


def memory_efficient_attention(query, key, value, attn_bias=None, p=0.0, scale=None,
                               *, op=None, output_dtype=None):
    q, k, v = query, key, value
    if p != 0 or op is not None or output_dtype not in (None, q.dtype):
        raise Unsupported("No dropout, forced xFormers operator or output conversion")
    if scale is not None and (type(scale) not in (float, int) or not math.isfinite(scale)):
        raise Unsupported("Expected a finite scalar attention scale")
    if (q.ndim not in (3, 4, 5) or k.ndim != q.ndim or v.ndim != q.ndim or
            q.shape[0] != k.shape[0] or q.shape[2:] != k.shape[2:] or k.shape[:-1] != v.shape[:-1]
            or min(q.shape + k.shape + v.shape) < 1 or
            q.dtype not in (torch.float32, torch.float16, torch.bfloat16) or
            any(t.dtype != q.dtype or t.device != q.device for t in (k, v))):
        raise Unsupported("Expected BMK, BMHK or BMGHK with matching batch, heads, dtype and device")
    if q.ndim == 5:
        # xFormers requires callers to expand grouped KV heads themselves.
        if isinstance(attn_bias, torch.Tensor):
            if attn_bias.shape != (len(q),*q.shape[2:4],q.shape[1],k.shape[1]):
                raise Unsupported("Expected grouped BGHMN additive bias")
            attn_bias = attn_bias.flatten(1,2)
        result = memory_efficient_attention(*(t.flatten(2,3) for t in (q,k,v)), attn_bias, scale=scale)
        return result.unflatten(2,q.shape[2:4])
    shape = (*q.shape[:-1], v.shape[-1])
    if isinstance(attn_bias, BlockDiagonalMask):
        return dispatch("memory_efficient_attention", Adapter("blocks", _blocks),
                        q,k,v,attn_bias,scale,output_shape=shape)
    if isinstance(attn_bias, LowerTriangularFromBottomRightMask):
        return dispatch("memory_efficient_attention", Adapter("suffix", _segment),
                        q,k,v,"right",attn_bias.window,scale,output_shape=shape)
    causal = type(attn_bias) is LowerTriangularMask
    mask = None if causal else attn_bias
    if mask is not None:
        shape = (q.shape[0], *q.shape[2:-1], q.shape[1], k.shape[1])
        if (not isinstance(mask, torch.Tensor) or mask.shape != shape or
                mask.dtype != q.dtype or mask.device != q.device):
            raise Unsupported("Expected exact BMN or BHMN additive bias on the query device")
    return dispatch("memory_efficient_attention", Adapter("sdpa", _attention),
                    q, k, v, mask, causal, scale, output_shape=(*q.shape[:-1], v.shape[-1]))


attn_bias = SimpleNamespace(**{name: globals()[name] for name in _X_BIASES})
fmha = SimpleNamespace(memory_efficient_attention=memory_efficient_attention,
                       attn_bias=attn_bias, **vars(attn_bias))
