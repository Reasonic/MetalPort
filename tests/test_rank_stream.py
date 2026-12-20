"""Safety and numerical contracts for rank-local streaming."""

import unittest

import torch
from torch import nn

from metalport.rank_stream import (
    local_weight,
    partition,
    resident,
    stream_groups,
    stream_parameters,
)
from metalport.runtime import Unsupported


class Weights(unittest.TestCase):
    def setUp(self):
        self.ctx = torch.inference_mode()
        self.ctx.__enter__()
        self.addCleanup(self.ctx.__exit__, None, None, None)
        self.meta = torch.empty(129, 95, device="meta")
        self.float8 = torch.ones(129, 95).to(torch.float8_e4m3fn)
        self.s = torch.ones(2, 1)

    def reject(self, w=None, s=None, target=None, **kwargs):
        args = dict(rank=0, world=1, device="cpu")
        args.update(kwargs)
        with self.assertRaises(Unsupported):
            local_weight(
                self.float8 if w is None else w,
                s,
                self.meta if target is None else target,
                **args,
            )

    def test_01_rank_bounds(self):
        for r in [-1, 2, True]:
            self.reject(s=self.s, rank=r, world=2)

    def test_02_uneven_axis(self):
        self.reject(s=self.s, target=torch.empty(64, 95, device="meta"), world=2)

    def test_03_ambiguous_tiling(self):
        with self.assertRaises(Unsupported):
            partition((128, 256), (64, 128), 0, 2)

    def test_04_wrong_target_dtype(self):
        self.reject(s=self.s, target=self.meta.long())

    def test_05_missing_scale(self):
        self.reject()

    def test_06_bad_scale_grid(self):
        self.reject(s=torch.ones(1, 2))

    def test_07_invalid_scales(self):
        for x in (0.0, -1.0, float("nan"), float("inf")):
            self.reject(s=self.s * x)

    def test_08_corrupt_fp8(self):
        self.float8.view(torch.uint8)[-1, 1] = 127
        self.reject(s=self.s)

    def test_09_checkpoint_alias(self):
        # A CPU replay must not mutate the host checkpoint through its parameter.
        original = torch.ones_like(self.meta, device="cpu")
        tmp = local_weight(original, None, self.meta, 0, 1, "cpu")
        tmp.zero_()
        self.assertTrue(original.all())

    def test_10_grad_scope(self):
        with torch.inference_mode(False), self.assertRaises(Unsupported):
            local_weight(torch.ones(129, 95), None, self.meta, 0, 1, "cpu")


class Lifetime(unittest.TestCase):
    def setUp(self):
        ctx = torch.inference_mode()
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)
        self.net = nn.Linear(3, 3, device="meta").eval()
        self.values = {"weight": torch.eye(3), "bias": torch.ones(3)}
        self.fields = {k: k for k in self.values}
        self.old = list(self.net.parameters())

    def read(self, k):
        return self.values[k], None

    def enter(self, **kw):
        return stream_parameters(
            self.net,
            kw.pop("fields", self.fields),
            kw.pop("read", self.read),
            device="cpu",
            **kw,
        )

    def tearDown(self):
        self.assertTrue(
            all(a is b for a, b in zip(self.old, self.net.parameters(), strict=True))
        )
        self.assertFalse(self.net._forward_hooks or self.net._forward_pre_hooks)

    def test_11_live_params(self):
        live = nn.Linear(3, 3).eval()
        with (
            self.assertRaises(Unsupported),
            resident(live, self.fields, self.read, rank=0, world=1, device="cpu"),
        ):
            pass

    def test_12_no_empty_group(self):
        with self.assertRaises(Unsupported), self.enter(fields={}):
            pass

    def test_13_mixed_train_eval(self):
        net = nn.Sequential(self.net).eval()
        net[0].train()
        with (
            self.assertRaises(Unsupported),
            resident(net, {"0.bias": "bias"}, self.read, rank=0, world=1, device="cpu"),
        ):
            pass

    def test_14_loading_exception(self):
        def fail(name):
            if name == "bias":
                raise OSError("short read")
            return self.read(name)

        with self.enter(read=fail), self.assertRaises(OSError):
            self.net(torch.ones(2, 3))

    def test_15_forward_exception(self):
        with self.enter():
            with self.assertRaises(RuntimeError):
                self.net(torch.ones(2, 4))
            self.assertTrue(torch.equal(self.net(torch.zeros(1, 3)), torch.ones(1, 3)))

    def test_16_nested_groups(self):
        model = nn.Sequential(nn.Sequential(self.net)).eval()
        with (
            self.assertRaises(Unsupported),
            stream_groups(model, ["0", "0.0"], self.read, device="cpu"),
        ):
            pass

    def test_17_field_plan_mutation(self):
        with self.enter():
            self.fields.clear()
            self.assertTrue(torch.equal(self.net(torch.zeros(1, 3)), torch.ones(1, 3)))

    def test_18_tied_use(self):
        model = nn.Sequential(self.net, self.net).eval()
        with (
            self.assertRaises(Unsupported),
            stream_groups(model, ["0", "1"], self.read, device="cpu"),
        ):
            pass

    def test_19_fused_parent(self):
        class Fused(nn.Module):
            def forward(self, x):
                return self.proj(x) * self.norm.weight

        model = Fused()
        model.proj = self.net
        model.norm = nn.LayerNorm(3, bias=False, device="meta")
        model.eval()
        weights = {"proj." + k: v for k, v in self.values.items()}
        weights["norm.weight"] = torch.arange(3).float()
        with stream_groups(model, ["proj"], lambda k: (weights[k], None), device="cpu"):
            self.assertTrue(
                torch.equal(
                    model(torch.ones(2, 3)), weights["norm.weight"].expand(2, -1) * 2
                )
            )
            self.assertTrue(model.norm.weight.is_meta)

    def test_20_persistent_cache(self):
        class Cached(nn.Linear):
            def forward(self, x):
                self.history.add_(1)
                return super().forward(x) + self.history

        net = Cached(3, 3, device="meta").eval()
        net.register_buffer("history", torch.zeros(1), persistent=False)
        with stream_parameters(net, self.fields, self.read, device="cpu"):
            for i in range(1, 4):
                self.assertTrue(torch.all(net(torch.zeros(1, 3)) == i + 1))
                self.assertTrue(net.weight.is_meta)


@unittest.skipUnless(torch.backends.mps.is_available(), "MPS required")
class RankNumerics(unittest.TestCase):
    """Compare every local value with a full CPU decode sliced after scaling."""

    @torch.inference_mode()
    def check(self, shape, axis, world=2, dtype=torch.bfloat16):
        g = torch.Generator().manual_seed(50951)
        x = torch.randn(shape, generator=g).to(torch.float8_e4m3fn)
        scale = torch.rand(tuple((n + 127) // 128 for n in shape), generator=g) + 0.1
        ref = (
            x.float()
            * scale.repeat_interleave(128, 0).repeat_interleave(128, 1)[
                : shape[0], : shape[1]
            ]
        ).to(dtype)
        for rank in range(world):
            expected = ref if axis is None else ref.chunk(world, axis)[rank]
            meta = torch.empty_like(expected, device="meta")
            value = local_weight(x, scale, meta, rank, world, "mps")
            self.assertTrue(torch.equal(value.cpu(), expected), f"{shape=} {rank=}")

    def test_21_replicated_latent(self):
        self.check((576, 256), None)

    def test_22_equal_rows(self):
        self.check((512, 256), 0)

    def test_23_equal_columns(self):
        self.check((256, 512), 1)

    def test_24_midtile_rows(self):
        self.check((576, 140), 0)

    def test_25_midtile_columns(self):
        self.check((177, 576), 1)

    def test_26_subtile_rows(self):
        self.check((64, 513), 0, 4)

    def test_27_subtile_columns(self):
        self.check((385, 64), 1, 4)

    def test_28_multi_tile_tail(self):
        self.check((768, 1028), 1, 4)

    def test_29_half_projection(self):
        self.check((258, 257), 0, 2, torch.float16)

    def test_30_full_precision_projection(self):
        self.check((513, 386), 1, 2, torch.float32)
