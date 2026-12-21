"""Device-independent policy tests plus a real Metal check when available."""

import gc
import os
from unittest import TestCase, skipUnless
from unittest.mock import patch
import weakref

import torch
from metalport import autotune as tune


class SelectionTests(TestCase):
    def setUp(self):
        env = patch.dict(os.environ, METALPORT_AUTOTUNE="1")
        cache = patch.object(tune, "_cache", {})
        for p in (env, cache):
            p.start()
            self.addCleanup(p.stop)

    def select(self, costs, *, key=(32,), outputs=None):
        clock = [0]
        calls = dict.fromkeys(costs, 0)

        def execute(name):
            i = calls[name]
            calls[name] += 1
            cost = costs[name]
            clock[0] += cost if isinstance(cost, int) else cost[i % len(cost)]
            if outputs and name in outputs:
                return outputs[name](i)
            return 1

        with patch.object(tune, "perf_counter_ns", side_effect=lambda: clock[0]):
            return tune.select(
                "demo",
                key,
                {k: lambda k=k: execute(k) for k in costs},
                lambda: None,
                lambda a, b: a == b,
            )

    def test_best_stable_compatible_and_cache(self):
        self.assertEqual(
            self.select(
                {"ref": 100, "slow": 80, "fast": 50, "bad": 10},
                outputs={"bad": lambda i: -1},
            ),
            "fast",
        )
        self.assertEqual(tune.reports()[0]["rejected"], {"bad": "output mismatch"})
        self.assertEqual(
            self.select({"ref": 10, "slow": 80, "fast": 50, "bad": 100}), "fast"
        )
        self.assertEqual(
            self.select({"ref": 10, "slow": 80, "fast": 50, "bad": 100}, key=(33,)),
            "ref",
        )

    def test_noisy_small_and_unstable_wins(self):
        for i, cost in enumerate((99, 100, [30, 40, 200])):
            self.assertEqual(self.select({"ref": 100, "alt": cost}, key=(i,)), "ref")
        self.assertEqual(
            self.select({"ref": 100, "alt": 1}, outputs={"alt": lambda i: int(i == 0)}),
            "ref",
        )

    def test_failure_and_opt_out(self):
        def fail(i):
            raise RuntimeError("device cannot compile")

        self.assertEqual(
            self.select({"ref": 100, "alt": 1}, outputs={"alt": fail}), "ref"
        )
        self.assertEqual(tune.reports()[0]["rejected"], {"alt": "RuntimeError"})
        with patch.dict(os.environ, METALPORT_AUTOTUNE="0"):
            self.assertEqual(self.select({"ref": 1, "alt": 0}, key=(35,)), "ref")
        with patch.object(tune, "_LIMIT", 1):
            self.assertEqual(self.select({"ref": 100, "alt": 1}, key=(36,)), "ref")
        self.assertEqual(len(tune.reports()), 1)

    def test_bits_finite_shape_and_lifetime(self):
        a = torch.zeros(3)
        self.assertFalse(tune.torch_exact(a, -a))
        self.assertFalse(tune.torch_exact(a, a[None]))
        self.assertFalse(tune.torch_exact(a, a.half()))
        self.assertFalse(tune.torch_exact(a + float("inf"), a + float("inf")))
        owner = weakref.ref(a)
        tune.select(
            "test",
            (3,),
            {"ref": lambda x=a: x, "alt": lambda x=a: x},
            lambda: None,
            tune.torch_exact,
        )
        del a
        gc.collect()
        self.assertIsNone(owner())

    def test_no_timing_inside_capture(self):
        with patch("metalport.graph.is_current_stream_capturing", return_value=True):
            self.assertFalse(tune.mps_ready())


@skipUnless(torch.backends.mps.is_available(), "requires MPS")
class DeviceTests(TestCase):
    @torch.inference_mode()
    def test_changing_inputs_shared_decision(self):
        from metalport.infer_paged import dense_decode

        gen = torch.Generator().manual_seed(763)
        with patch.object(tune, "_cache", {}):
            for n in (4113, 4127):
                q, k, v = [
                    torch.randn(1, h, length, 64, generator=gen).half().to("mps")
                    for h, length in ((16, 1), (2, n), (2, n))
                ]
                with patch.dict(os.environ, METALPORT_AUTOTUNE="0"):
                    ref = dense_decode(q, k, v, None, None)
                for count in (8, 4, 2):
                    with patch("metalport.autotune.select", return_value=count):
                        self.assertTrue(
                            tune.torch_exact(ref, dense_decode(q, k, v, None, None))
                        )
                self.assertTrue(
                    tune.torch_exact(ref, dense_decode(q, k, v, None, None))
                )
            self.assertEqual(len(tune.reports()), 1)
            self.assertEqual(tune.reports()[0]["rejected"], {})

    @torch.no_grad()
    def test_packed_rejection_keeps_native_output(self):
        import metalport
        from metalport.linear_cache import LinearCache

        # Same projection as hardware._packed. Some PyTorch builds reduce it
        # differently. Exercise the public fallback on two fresh activations.
        gen = torch.Generator(device="cpu").manual_seed(108)
        w = torch.randn(1024, 1024, generator=gen, device="cpu").mul_(0.02)
        weight = torch.nn.Parameter(w.bfloat16().float().to("mps"))
        cache = LinearCache()
        for _ in range(3):
            x = torch.randn(1, 1024, generator=gen, device="cpu").to("mps")
            expected = torch.nn.functional.linear(x, weight)
            with metalport.enable(
                "mps", placement="dynamic", pack_linear=cache
            ) as state:
                actual = torch.nn.functional.linear(x, weight)
            self.assertTrue(tune.torch_exact(expected, actual))
            if state.counts["linear/reduction_mismatch"]:
                self.assertEqual(cache.nbytes, 0)
