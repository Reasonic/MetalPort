"""CPU-only mathematical and lifecycle checks. No model or accelerator imports."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from .residency import ResidentGenerator
from .projections import PackedProjections, dense_chunks
from .fastwan import PackedBlock, latent_shape


class Backend:
    concatenate = staticmethod(np.concatenate)
    split = staticmethod(np.split)

    @staticmethod
    def eval(*values):
        pass


class Affine:
    def __init__(self, weight, bias=None):
        self.params = (weight,)
        self.width = weight.shape[1]
        self.bias = bias
        self.group_size = 64

    def __call__(self, x):
        out = np.einsum("...i,oi->...o", x, self.params[0])
        return out if self.bias is None else out + self.bias


class ProjectionTests(unittest.TestCase):
    def test_shared_projection(self):
        rng = np.random.default_rng(108)
        for widths in ((16, 16, 16), (16, 4, 4), (19, 19)):
            for biased in (True, False):
                layers = [Affine(rng.integers(-5, 5, (w, 12)).astype(np.float16),
                                 rng.integers(-5, 5, w).astype(np.float16) if biased else None)
                          for w in widths]
                group = PackedProjections(Backend, *layers)
                for length in (1, 13):
                    x = rng.integers(-3, 3, (2, length, 12)).astype(np.float16)
                    actual = group(x)
                    self.assertEqual(len(actual), len(layers))
                    for a, layer in zip(actual, layers):
                        np.testing.assert_array_equal(a, layer(x))
                        self.assertEqual(a.dtype, layer(x).dtype)

    def test_quantized_rows_preserved(self):
        def packed(n):
            layer = Affine(np.full((n, 16), n, np.uint32))
            layer.width = 64
            layer.params += (np.full((n, 1), n + 1, np.float16),
                             np.full((n, 1), -n, np.float16))
            return layer
        layers = [packed(n) for n in (8, 2, 2)]
        candidate = PackedProjections(Backend, *layers)
        for a, parts in zip(candidate.linear.params, zip(*(p.params for p in layers))):
            np.testing.assert_array_equal(a, np.vstack(parts))
            self.assertEqual(a.dtype, parts[0].dtype)
        layers[0].group_size = 32
        with self.assertRaises(ValueError):
            PackedProjections(Backend, *layers)

    def test_reject_incompatible(self):
        layer = Affine(np.ones((6, 4)))
        for other in (Affine(np.ones((4, 5))), Affine(np.ones((4, 4), np.float16)),
                      Affine(np.ones((4, 4)), np.ones(4))):
            with self.assertRaises(ValueError):
                PackedProjections(Backend, layer, other)

    def test_dense_permutation_and_tails(self):
        rng = np.random.default_rng(22)
        for n, rows, interval in ((1, 9, 1), (17, 4, 3), (16, 4, 2), (9, 1, 20)):
            x = rng.normal(size=(2, n, 12))
            pos = rng.normal(size=(1, n, 12))
            layers = [Affine(rng.normal(size=(12, 12)) * .1) for _ in range(3)]
            group = PackedProjections(Backend, *layers)

            def project(part, start):
                return group(part + pos[:, start:start+part.shape[1]])

            def attend(q, k, v):
                self.assertEqual(k.shape[1], n)
                self.assertEqual(v.shape[1], n)
                scores = np.einsum("btd,bsd->bts", q, k)
                probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
                return np.einsum("bts,bsd->btd", probs / probs.sum(axis=-1, keepdims=True), v)

            ref = x + attend(*(layer(x + pos) for layer in layers))
            fences = []
            parts = dense_chunks(x, rows=rows, fence_interval=interval, project=project,
                                 combine=lambda a: np.concatenate(a, axis=1), attend=attend,
                                 finish=lambda a, b: a + b,
                                 evaluate=lambda *args: fences.append(len(args)))
            np.testing.assert_allclose(np.concatenate(parts, axis=1), ref, rtol=1e-12, atol=1e-12)
            self.assertEqual(sum(fences), len(parts) * 4 + 2)
            self.assertEqual(len(fences), 2 * ((len(parts) + interval - 1)//interval) + 1)


class WanBlockTests(unittest.TestCase):
    def test_packed_block_against_unchunked(self):
        rng = np.random.default_rng(3)
        batch, length, width, heads = 2, 13, 12, 3
        x = rng.normal(size=(batch, length, width))
        layers = {"attn1.to_" + name: Affine(rng.normal(size=(width, width)) * .2,
                                             rng.normal(size=width)) for name in "qkv"}
        table = rng.normal(size=(1, 6, width))
        t = rng.normal(size=(batch, 6, width))
        weights = {"scale_shift_table": table, "attn1.norm_q.weight": rng.normal(size=width),
                   "attn1.norm_k.weight": rng.normal(size=width)}
        angle = rng.normal(size=(1, length, 1, width//heads//2))
        rope = np.cos(angle), np.sin(angle)
        context = rng.normal(size=(batch, 1, width))

        def norm(a, w, eps):
            return w * a / np.sqrt(np.mean(a*a, axis=-1, keepdims=True) + eps)

        def rotate(a, c, s):
            left, right = a[..., ::2], a[..., 1::2]
            return np.stack((left*c - right*s, left*s + right*c), axis=-1).reshape(a.shape)

        def modulate(a, scale, shift):
            return a * (1 + scale) + shift

        def finish(a, y, gate, fs, fc, fg, kv):
            return a + gate * y.reshape(a.shape) + fs * fc + fg * kv

        def attention(q, k, v, head_chunk):
            self.assertEqual(k.shape[1], length)
            self.assertEqual(v.shape[1], length)
            out = []
            for start in range(0, heads, head_chunk):
                h = slice(start, start+head_chunk)
                score = np.einsum("bthd,bshd->bhts", q[:,:,h], k[:,:,h]) / np.sqrt(q.shape[-1])
                p = np.exp(score - score.max(axis=-1, keepdims=True))
                out.append(np.einsum("bhts,bshd->bthd", p / p.sum(axis=-1, keepdims=True), v[:,:,h]))
            return np.concatenate(out, axis=2)

        block = SimpleNamespace(heads=heads, linears=layers, other=weights, finish=finish)
        # Reference uses separate projections, with every query evaluated at once.
        shift, scale, gate, fs, fc, fg = np.split(table+t, 6, axis=1)
        inp = modulate(x, scale, shift)
        q, k, v = [layers["attn1.to_"+key](inp) for key in "qkv"]
        shape = (batch, length, heads, -1)
        q = rotate(norm(q, weights["attn1.norm_q.weight"], 1e-6).reshape(shape), *rope)
        k = rotate(norm(k, weights["attn1.norm_k.weight"], 1e-6).reshape(shape), *rope)
        ref = finish(x, attention(q, k, v.reshape(shape), heads), gate, fs, fc, fg, context)
        backend = SimpleNamespace(concatenate=np.concatenate, split=np.split, eval=Backend.eval,
                                  fast=SimpleNamespace(rms_norm=norm))
        shim = SimpleNamespace(mx=backend, rotary=rotate, modulate=modulate,
                               full_attention_by_head=attention,
                               head_major_chunks=lambda parts: np.concatenate(parts, axis=1))
        with patch.dict("sys.modules", {"wan_mlx": shim}):
            for interval, rows, group in ((1, 5, 1), (2, 4, 2), (4, 64, 3)):
                candidate = PackedBlock(block, interval)
                out = candidate.chunked(x, t, rope, context, rows, head_chunk=group)
                np.testing.assert_allclose(out, ref, rtol=1e-12, atol=1e-12)


class SessionTests(unittest.TestCase):
    def make(self):
        def infer(model, context, seed, frames):
            if seed == -1:
                raise RuntimeError("partial request")
            return (context, seed, frames)
        return ResidentGenerator(encode=lambda prompt: prompt.upper(), load_model=object,
                                 infer=infer, load_decoder=object,
                                 decode=lambda decoder, latent, **kwargs: latent)

    def test_request_isolation(self):
        with self.make() as generate:
            a, hits = generate("one", seed=0, frames=5)
            self.assertFalse(any(hits.values()))
            b, hits = generate("one", seed=1, frames=81)
            self.assertTrue(all(hits.values()))
            self.assertEqual(b, ("ONE", 1, 81))
            c, hits = generate("two", seed=0, frames=5)
            self.assertEqual(c, ("TWO", 0, 5))
            self.assertEqual(hits, dict(prompt=False, model=True, decoder=True))
            d, hits = generate("one", seed=0, frames=5)
            self.assertFalse(hits["prompt"])
            self.assertEqual(d, a)
        with self.assertRaises(RuntimeError):
            generate("one", seed=0, frames=5)

    def test_failed_inference_evicts(self):
        with self.make() as generate:
            generate("a", seed=2, frames=1)
            with self.assertRaises(RuntimeError):
                generate("a", seed=-1, frames=1)
            _, hits = generate("a", seed=2, frames=1)
            self.assertFalse(any(hits.values()))

    def test_latent_shapes(self):
        self.assertEqual(latent_shape(832, 480, 81), (1, 16, 21, 60, 104))
        self.assertEqual(latent_shape(1280, 720, 160), (1, 16, 41, 90, 160))
        for bad in [(832, 475, 81), (0, 480, 81), (1280, 720, 3)]:
            with self.assertRaises(ValueError):
                latent_shape(*bad)
