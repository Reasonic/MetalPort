"""MLX transformer stack for Wan 2.1 T2V. Torch owns the input and output layers."""
from contextlib import contextmanager
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / ".cache/wan-mlx"))
from metalport.sampling import stratified_indices
from metalport.mlx_ops import Linear, attention, mx, rotary, head_major_chunks, full_attention_by_head


def array(t):
    return mx.array(t.detach().cpu().contiguous().numpy())


@mx.compile
def modulate(x, scale, shift):
    y = mx.fast.layer_norm(x.astype(mx.float32), None, None, 1e-6)
    return (y * (scale + 1) + shift).astype(x.dtype)


@mx.compile
def residual(x, y, gate):
    return (x.astype(mx.float32) + gate*y).astype(x.dtype)


@mx.compile
def gelu(x):
    y = x.astype(mx.float32)
    return (0.5*y*(1+mx.tanh(0.7978845608028654*y*(1+0.044715*y*y)))).astype(x.dtype)


class Block:
    join_queries = False
    fused_calls = 0
    fused_rotary = False

    def __init__(self, source, bits):
        self.heads = source.attn1.heads
        self.linears = {name: Linear(array(layer.weight), array(layer.bias), bits=bits)
                        for name,layer in source.named_modules() if isinstance(layer,torch.nn.Linear)}
        if len(self.linears) != 10:
            raise ValueError("Expected a Wan text-only transformer block")
        self.other = {name: array(t) for name,t in source.named_parameters()
                      if name.rsplit(".",1)[0] not in self.linears}
        mx.eval(*self.other.values())
        self.nbytes = sum(w.nbytes for w in (*self.linears.values(), *self.other.values()))

    def project(self, name, x, rope=None):
        branch, _, which = name.partition(".")
        y = self.linears[branch+".to_"+which](x)
        if self.fused_rotary and rope is not None and which in ("q", "k"):
            from metalport.mlx_rotary import fused_rms_rotary
            result = fused_rms_rotary(y, self.other[branch+".norm_"+which+".weight"], *rope, self.heads, trial=True)
            if result is not None:
                self.fused_calls += 1
                return result
        if which != "v":
            y = mx.fast.rms_norm(y, self.other[branch+".norm_"+which+".weight"], 1e-6)
        y = y.reshape(*y.shape[:2],self.heads,-1)
        return y if rope is None else rotary(y,*rope)

    def __call__(self, x, t, rope, kv):
        shift, scale, gate, fshift, fscale, fgate = mx.split(
            self.other["scale_shift_table"] + t, 6, axis=1)
        n = modulate(x,scale,shift)
        y = attention(self.project("attn1.q",n,rope),self.project("attn1.k",n,rope),
                      self.project("attn1.v",n))
        return self.finish(x,y,gate,fshift,fscale,fgate,kv)

    def finish(self,x,y,gate,fshift,fscale,fgate,kv):
        x = residual(x,self.linears["attn1.to_out.0"](y.reshape(x.shape)),gate)
        n = mx.fast.layer_norm(x.astype(mx.float32),self.other["norm2.weight"],
                               self.other["norm2.bias"],1e-6).astype(x.dtype)
        y = attention(self.project("attn2.q",n),*kv)
        x = x + self.linears["attn2.to_out.0"](y.reshape(x.shape))
        y = gelu(self.linears["ffn.net.0.proj"](modulate(x,fscale,fshift)))
        return residual(x,self.linears["ffn.net.2"](y),fgate)

    def chunked(self,x,t,rope,kv,rows,indices=None,head_chunk=None):
        """Share global keys and values, bound the query and MLP intermediates."""
        shift,scale,gate,fshift,fscale,fgate = mx.split(self.other["scale_shift_table"]+t,6,axis=1)
        starts = range(0,x.shape[1],rows)
        # Keep the original projection tile sizes and rounding. For moderate
        # dense sequences, share normalized inputs and issue SDPA once per
        # head across all query tiles. Larger grids retain bounded memory.
        joined = self.join_queries
        if joined and (indices is not None or head_chunk is None or x.size > 2**26):
            raise ValueError("Joined queries require bounded dense head batching")
        queries,keys,values = [],[],[]
        source,positions = x,rope
        if indices is not None:
            indices = mx.array(indices)
            source = mx.take(x, indices, axis=1)
            positions = tuple(mx.take(r, indices, axis=1) for r in rope)
        for i in range(0,source.shape[1],rows):
            n = modulate(source[:,i:i+rows],scale,shift)
            pos = tuple(r[:,i:i+rows] for r in positions)
            if joined:
                queries.append(self.project("attn1.q",n,pos))
            k = self.project("attn1.k",n,pos)
            v = self.project("attn1.v",n)
            if not joined:
                mx.eval(k,v)
            keys.append(k)
            values.append(v)
        if head_chunk is None:
            k,v = mx.concatenate(keys,axis=1),mx.concatenate(values,axis=1)
        else:
            k,v = head_major_chunks(keys),head_major_chunks(values)
        if joined:
            joined_y = full_attention_by_head(head_major_chunks(queries),k,v,head_chunk)
            del queries,k,v
        else:
            mx.eval(k,v)
        del keys,values,source,positions,n
        results = []
        for i in starts:
            part = x[:,i:i+rows]
            if joined:
                y = joined_y[:,i:i+rows]
            else:
                q = self.project("attn1.q",modulate(part,scale,shift),tuple(r[:,i:i+rows] for r in rope))
                y = attention(q,k,v) if head_chunk is None else full_attention_by_head(q,k,v,head_chunk)
            out = self.finish(part,y,gate,fshift,fscale,fgate,kv)
            mx.eval(out)
            results.append(out)
        x = mx.concatenate(results,axis=1)
        mx.eval(x)
        return x


class Stack(torch.nn.Module):
    """One Torch/MLX boundary per step, with request-local context projections."""
    def __init__(self, blocks, bits):
        super().__init__()
        self.layers = [Block(layer,bits) for layer in blocks]
        self.nbytes = sum(b.nbytes for b in self.layers)
        self.kv = None
        self.cache = None
        self.chunk_rows = None
        self.kv_stride = 1
        self.head_chunk = None
        self.progress = None

    def forward(self, hidden, text, time_proj, freqs):
        if self.kv is None:
            context = array(text)
            self.kv = [(b.project("attn2.k",context), b.project("attn2.v",context)) for b in self.layers]
            self.rope = (array(freqs[0][...,::2]), array(freqs[1][...,1::2]))
            mx.eval(self.kv,self.rope)
        x, t = array(hidden), array(time_proj.float())
        if self.head_chunk is not None and (self.chunk_rows is None or self.kv_stride!=1):
            raise ValueError("Head batches require chunked dense attention")
        if self.kv_stride != 1 and self.chunk_rows is None:
            raise ValueError("Stratified attention requires chunked execution")
        if self.chunk_rows is not None:
            if self.chunk_rows<1 or self.cache is not None:
                raise ValueError("Use positive chunk size without step reuse")
            for i,(layer,kv) in enumerate(zip(self.layers,self.kv)):
                indices = None
                if self.kv_stride != 1:
                    indices = stratified_indices(x.shape[1],self.kv_stride,i)
                x = layer.chunked(x,t,self.rope,kv,self.chunk_rows,indices,self.head_chunk)
                if self.progress:
                    self.progress(i+1)
            return torch.from_numpy(np.array(x)).to(hidden.device)
        first = self.layers[0](x,t,self.rope,self.kv[0])
        def remaining():
            y = first
            for b,kv in zip(self.layers[1:], self.kv[1:]):
                y = b(y,t,self.rope,kv)
            return y
        if self.cache is None:
            x = remaining()
        else:
            def distance(a,b):
                return (mx.mean(mx.abs(a-b))/mx.maximum(mx.mean(mx.abs(b)),1e-8)).item()
            probe = first.astype(mx.float32) - x
            delta = self.cache.evaluate(probe,distance,lambda: remaining().astype(mx.float32)-first)
            x = (first+delta).astype(x.dtype)
        mx.eval(x)
        return torch.from_numpy(np.array(x)).to(hidden.device)


class WanMLX:
    def __init__(self, net, bits):
        if (net.config.eps != 1e-6 or net.config.image_dim is not None or net.training
                or net.dtype != torch.float16 or mx.default_device() != mx.gpu):
            raise ValueError("Expected an eval FP16 Wan 2.1 text model and MLX GPU")
        self.stack = Stack(net.blocks,bits)
        net.blocks = torch.nn.ModuleList([self.stack])
        self.net = net.to("mps").eval()
        self.dtype = torch.float16
        mx.clear_cache()

    @contextmanager
    def predictor(self, context):
        shape = None
        def predict(latents,t):
            nonlocal shape
            if shape is None:
                shape = latents.shape
            if shape != latents.shape:
                raise ValueError("Create a new predictor for each video shape")
            n = context.shape[0]
            x = latents.to(self.dtype).expand(n,-1,-1,-1,-1).contiguous()
            return self.net(x,t.expand(n),context,return_dict=False)[0]
        try:
            yield predict
        finally:
            self.stack.kv = self.stack.rope = None
            self.stack.cache = None
            mx.clear_cache()
