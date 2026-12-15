"""Optional MLX building blocks for encoder and autoregressive inference."""
import math
import mlx.core as mx


def grouped_attention(q,k,v,*,mask=None):
    """BHTD scaled attention with shared key/value heads and optional explicit mask."""
    if (q.ndim!=4 or k.ndim!=4 or k.shape!=v.shape or q.shape[0]!=k.shape[0]
            or min(*q.shape,*k.shape)<1 or q.shape[1]%k.shape[1] or q.shape[-1]!=k.shape[-1]
            or not q.dtype==k.dtype==v.dtype):
        raise ValueError("Invalid grouped attention dimensions")
    return mx.fast.scaled_dot_product_attention(q,k,v,scale=1/math.sqrt(q.shape[-1]),mask=mask)


class KV:
    """Request-local KV history for one layer, one prompt, fixed token limit."""
    def __init__(self,capacity):
        if capacity<1:
            raise ValueError("Empty context")
        self.capacity = capacity
        self.length = 0
        self.k = self.v = None

    def append(self,k,v):
        if (k.ndim!=4 or min(k.shape)<1 or k.shape!=v.shape or k.dtype!=v.dtype
                or self.length+k.shape[2]>self.capacity):
            raise ValueError("KV shape or capacity")
        if self.length:
            if self.k.shape[:2]!=k.shape[:2] or self.k.shape[-1]!=k.shape[-1] or self.k.dtype!=k.dtype:
                raise ValueError("KV contract changed")
            k = mx.concatenate([self.k,k],axis=2)
            v = mx.concatenate([self.v,v],axis=2)
        self.k,self.v,self.length = k,v,k.shape[2]
        return k,v
