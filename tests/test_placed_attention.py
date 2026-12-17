"""Placement isolation, padding semantics and cached causal decoding."""

from tempfile import TemporaryDirectory

from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.overrides import TorchFunctionMode

import metalport
from metalport.attention import flash_attn_func
from metalport.compiler import use_compiler
from metalport.compiler import hf_backend
from metalport.runtime import Adapter, Unsupported, session


class Observe(TorchFunctionMode):
    def __init__(self):
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.nn.functional.scaled_dot_product_attention:
            self.calls += 1
        return func(*args, **(kwargs or {}))


@unittest.skipUnless(torch.backends.mps.is_available(), "Needs MPS")
class PlacedAttention(unittest.TestCase):
    def test_mode_restoration_and_hooks(self):
        x = torch.randn(1, 12, 4, 32, device="mps")
        gold = torch.nn.functional.scaled_dot_product_attention(
            *([x.transpose(1, 2)] * 3)
        ).transpose(1, 2)
        observer = Observe()
        with observer, metalport.enable("mps") as state:
            y = flash_attn_func(x, x, x)
            self.assertTrue(torch.equal(y, gold))
            with self.assertRaises(Unsupported):
                flash_attn_func(x, x, x, dropout_p=0.1)
            with self.assertRaises(Unsupported):
                flash_attn_func(x, x, x, window_size=(-1.0, -1.0))
            self.assertTrue(torch.zeros(1).cuda().is_mps)
            self.assertEqual(state.counts["flash_attn_func/sdpa"], 1)
            nested = Observe()
            with nested:
                flash_attn_func(x, x, x)
            self.assertEqual(nested.calls, 1)
            self.assertEqual(observer.calls, 2)
            with session(
                "mps", overrides={"flash_attn_func": Adapter("test", lambda q, *args: q.cuda())}
            ) as counts:
                self.assertTrue(torch.equal(flash_attn_func(x, x, x), x))
                self.assertEqual(counts["flash_attn_func/test"], 1)

    @unittest.skipUnless(find_spec("transformers"), "Needs Transformers")
    def test_padded_suffix_and_decode_cache(self):
        import transformers

        if not transformers.__version__.startswith("4.57."):
            self.skipTest("Requires Transformers 4.57")
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS as masks
        from transformers import modeling_utils  # noqa: F401

        mod = SimpleNamespace(training=False, is_causal=True)
        with TemporaryDirectory() as root, use_compiler(), metalport.enable("mps", root=root):
            q = torch.zeros(3, 2, 4, 32, device="mps")
            k = torch.zeros(3, 2, 6, 32, device="mps")
            v = torch.arange(6, device="mps", dtype=torch.float32)[None, None, :, None].expand(
                3, 2, 6, 32
            )
            alive = torch.tensor(
                [[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0]],
                device="mps",
                dtype=torch.bool,
            )
            registry = masks[hf_backend.KEY]
            mask = registry(
                batch_size=3,
                cache_position=torch.arange(2, 6, device="mps"),
                kv_length=6,
                attention_mask=alive,
            )
            self.assertFalse(hasattr(alive, "_metalport_causal"))
            y, _ = hf_backend.attention(mod, q, k, v, mask, is_causal=False)
            expected = torch.tensor(
                [[2.0, 2.5, 3.0, 3.5], [1.0, 1.5, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
            )
            torch.testing.assert_close(y[:, :, 0, 0].cpu(), expected)
            with self.assertRaises(Unsupported):
                registry(3, torch.arange(4, device="mps"), 6, mask_function=lambda *a: True)
            for bad in (alive.int(), alive[:, :3], alive.cpu(), alive[:, None, None, :]):
                with self.assertRaises(Unsupported):
                    hf_backend.attention(mod, q, k, v, bad)
            with patch.object(hf_backend, "_kernel", wraps=hf_backend._kernel) as compiled:
                for end in (4, 5, 6):
                    y, _ = hf_backend.attention(
                        mod, q[:, :, :1], k[:, :, :end], v[:, :, :end], alive[:, :end]
                    )
                    self.assertAlmostEqual(y[0, 0, 0, 0].item(), (end + 1) / 2, places=5)
                    compiled.assert_called_with(False, 0)
        self.assertNotIn(hf_backend.KEY, masks)
