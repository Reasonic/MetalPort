"""Opt-in resident FastWan, kept separate from the released CLI."""
from contextlib import contextmanager

from .projections import PackedProjections, dense_chunks
from .residency import ResidentGenerator


class PackedBlock:
    """Dense chunked MLX candidate for a Wan block. Keep the reference for comparison."""

    def __init__(self, block, interval):
        from wan_mlx import mx
        self._block = block
        self._interval = interval
        self._qkv = PackedProjections(mx, *(block.linears["attn1.to_" + p] for p in "qkv"))

    def project(self, *args):
        return self._block.project(*args)

    def chunked(self, x, t, rope, kv, rows, indices=None, head_chunk=None):
        from wan_mlx import mx, modulate, rotary, full_attention_by_head, head_major_chunks
        b = self._block
        if indices is not None or head_chunk is None:
            return b.chunked(x, t, rope, kv, rows, indices, head_chunk)
        shift, scale, gate, fs, fc, fg = mx.split(b.other["scale_shift_table"] + t, 6, axis=1)

        def project(part, start):
            n = modulate(part, scale, shift)
            pos = tuple(r[:, start:start + part.shape[1]] for r in rope)
            shape = (*part.shape[:2], b.heads, -1)
            q, k, v = self._qkv(n)
            q = mx.fast.rms_norm(q, b.other["attn1.norm_q.weight"], 1e-6)
            k = mx.fast.rms_norm(k, b.other["attn1.norm_k.weight"], 1e-6)
            return rotary(q.reshape(shape), *pos), rotary(k.reshape(shape), *pos), v.reshape(shape)

        parts = dense_chunks(
            x, rows=rows, fence_interval=self._interval, project=project,
            combine=head_major_chunks, evaluate=mx.eval,
            attend=lambda q, k, v: full_attention_by_head(q, k, v, head_chunk),
            finish=lambda part, out: b.finish(part, out, gate, fs, fc, fg, kv))
        result = mx.concatenate(parts, axis=1)
        mx.eval(result)
        return result


def latent_shape(width, height, frames):
    if any(type(v) is not int for v in (width, height, frames)):
        raise ValueError("Expected integer dimensions")
    if min(width, height) < 16 or width % 16 or height % 16 or not 5 <= frames <= 4093:
        raise ValueError("Expected multiples of 16 and 5 to 4093 frames")
    return (1, 16, 1 + (frames + 2) // 4, height // 8, width // 8)


@contextmanager
def fastwan_session(*, rows=8192, heads=1, packed=False, fence_interval=1):
    """Call the yielded session with a prompt, width, height, frames and seed.

    Returns uint8 RGB frames and per-slot cache hit flags. The reference
    three-step sampler owns a fresh predictor and generator on each request.
    """
    if any(type(v) is not int or v < 1 for v in (rows, heads, fence_interval)) or heads > 12:
        raise ValueError("Invalid chunk size, head count or evaluation interval")
    if not packed and fence_interval != 1:
        raise ValueError("Only the packed block supports delayed evaluation")
    from wan_trials import encode, fastwan, mx, release, sample, session, torch
    from wan_tiny import TinyDecoder

    def load():
        model = fastwan(rows=rows, head_chunk=heads, kv_stride=1)
        if packed:
            model.stack.layers = [PackedBlock(layer, fence_interval) for layer in model.stack.layers]
        return model

    def embed(prompt):
        context = encode([prompt]).half()
        release()
        return context

    def infer(model, context, *, width, height, frames, seed):
        rng = torch.Generator().manual_seed(seed)
        z = torch.randn(latent_shape(width, height, frames), generator=rng).to("mps")
        latent, _ = sample(model, context, z, rng)
        return latent

    def decode(decoder, latent, *, width, height, frames, seed):
        pixels = decoder.decode(latent)
        if pixels.shape != (4 * latent.shape[2] - 3, height, width, 3):
            raise ValueError("Unexpected decoded video dimensions")
        return pixels[:frames]

    with session("mps"):
        if mx.default_device() != mx.gpu:
            raise RuntimeError("Expected MLX GPU")
        with ResidentGenerator(encode=embed, load_model=load, infer=infer,
                               load_decoder=TinyDecoder, decode=decode) as generate:
            yield generate
