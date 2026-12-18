"""Optional MLX kernels. Import this module explicitly on Apple silicon."""
import math
import mlx.core as mx
import mlx.nn as nn


@mx.compile
def swiglu(gate, up):
    """SwiGLU for separate projections or two views of a packed projection."""
    return nn.silu(gate) * up


@mx.compile
def adapter_swiglu(gate, up, gate_delta, up_delta):
    """Fuse the two additive adapter updates into the activation."""
    return nn.silu(gate + gate_delta) * (up + up_delta)


class Linear:
    """Resident output-by-input matrix, optionally packed in affine uint8 groups."""

    def __init__(self, weight, bias=None, *, bits=16, group_size=64):
        if (weight.ndim != 2 or min(weight.shape) < 1 or weight.dtype != mx.float16
                or (bias is not None and (bias.shape != (weight.shape[0],) or bias.dtype != weight.dtype))):
            raise ValueError("Expected a half-precision matrix and optional output bias")
        self.width = weight.shape[1]
        self.bias = bias
        self.group_size = group_size
        if bits == 8 and group_size in (32, 64, 128) and self.width % group_size == 0:
            self.params = mx.quantize(weight, group_size=group_size, bits=8)
        elif bits == 16:
            self.params = (weight,)
        else:
            raise ValueError("Use FP16 or 8-bit weights with aligned groups")
        mx.eval(*self.params)

    @property
    def nbytes(self):
        return sum(p.nbytes for p in self.params) + (0 if self.bias is None else self.bias.nbytes)

    def __call__(self, x):
        if x.ndim < 2 or x.shape[-1] != self.width or x.dtype != mx.float16:
            raise ValueError("Expected FP16 activations with matching input width")
        if len(self.params) == 1:
            w = self.params[0].T
            return x @ w if self.bias is None else mx.addmm(self.bias, x, w)
        out = mx.quantized_matmul(x, *self.params, group_size=self.group_size, bits=8)
        return out if self.bias is None else out + self.bias


class InputMajorLinear(nn.Module):
    """Store a frozen FP16 projection in the multiplication's input-by-output order."""

    def __init__(self, layer):
        super().__init__()
        if (layer.weight.ndim != 2 or layer.weight.dtype != mx.float16
                or layer.bias.shape != (layer.weight.shape[0],) or layer.bias.dtype != mx.float16):
            raise ValueError("Expected a biased FP16 projection")
        self.weight = mx.contiguous(layer.weight.T)
        self.bias = layer.bias

    def __call__(self, x):
        return mx.addmm(self.bias, x, self.weight)


def attention(q, k, v):
    """Fused dense BTHD attention. No masks, dropout, or grouped heads."""
    if (q.ndim != 4 or k.ndim != 4 or v.shape != k.shape or q.shape[0] != k.shape[0]
            or q.shape[2:] != k.shape[2:] or min(*q.shape, *k.shape) < 1
            or q.dtype != k.dtype or q.dtype != v.dtype or q.dtype not in (mx.float16, mx.bfloat16)):
        raise ValueError("Expected compatible BTHD arrays")
    return mx.fast.scaled_dot_product_attention(
        q.swapaxes(1, 2), k.swapaxes(1, 2), v.swapaxes(1, 2),
        scale=1 / math.sqrt(q.shape[-1]), force_fused=True).swapaxes(1, 2)


@mx.compile
def rotary(x, cos, sin):
    """Interleaved rotation of BTHD heads with FP32 half-width frequencies."""
    a, b = x[..., ::2].astype(mx.float32), x[..., 1::2].astype(mx.float32)
    return mx.stack((a*cos-b*sin, a*sin+b*cos), axis=-1).reshape(x.shape).astype(x.dtype)


def head_major_chunks(parts):
    """Join BTHD projection chunks in BH(Total T)D storage, return a BTHD view."""
    if not parts or any(t.ndim != 4 or min(t.shape)<1 or
                        t.shape[0]!=parts[0].shape[0] or t.shape[2:]!=parts[0].shape[2:]
                        or t.dtype!=parts[0].dtype for t in parts):
        raise ValueError("Expected compatible nonempty BTHD chunks")
    packed = mx.concatenate([part.swapaxes(1,2) for part in parts],axis=2)
    return mx.contiguous(packed).swapaxes(1,2)


def full_attention_by_head(q,k,v,heads_per_call=1):
    """Run independent attention heads in small batches, preserving every token."""
    if (not isinstance(heads_per_call,int) or heads_per_call<1 or q.ndim!=4 or
            k.ndim!=4 or k.shape!=v.shape or q.shape[2:]!=k.shape[2:] or q.shape[2]<1):
        raise ValueError("Expected matching attention heads and positive batch size")
    if heads_per_call>=q.shape[2]:
        return attention(q,k,v)
    pieces=[]
    for start in range(0,q.shape[2],heads_per_call):
        stop=start+heads_per_call
        pieces.append(attention(q[:,:,start:stop],k[:,:,start:stop],v[:,:,start:stop]))
    return mx.concatenate(pieces,axis=2)


def dense_self_attention(q, k, v):
    """Schedule long head-major BTHD self-attention without splitting tokens."""
    from .mlx_rotary import supported
    if (q.ndim == 4 and q.shape == k.shape == v.shape and q.shape[0] == 1
            and q.shape[1] >= 10000 and q.shape[2] >= 2 and q.shape[3] == 128
            and mx.default_device() == mx.gpu and supported()):
        return full_attention_by_head(q, k, v, heads_per_call=1)
    return attention(q, k, v)
