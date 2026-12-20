"""Shape-aligned replay must be autoregressive and preserve state on failure."""

import importlib.util
import unittest
from unittest.mock import patch

import torch

from metalport.graph import capture_decoder
from metalport.runtime import Unsupported


@unittest.skipUnless(
    torch.backends.mps.is_available() and importlib.util.find_spec("transformers"),
    "requires MPS and Transformers",
)
class CausalTests(unittest.TestCase):
    def model(self, family, impl):
        import transformers as tr

        if family == "alibi":
            cfg = tr.BloomConfig(n_layer=2, hidden_size=64, n_head=4, vocab_size=301)
            cls = tr.BloomForCausalLM
        elif family == "gpt":
            cfg = tr.GPT2Config(
                n_layer=2,
                n_embd=64,
                n_head=4,
                n_positions=48,
                vocab_size=301,
                bos_token_id=0,
                eos_token_id=1,
            )
            cls = tr.GPT2LMHeadModel
        else:
            cfg = tr.LlamaConfig(
                hidden_size=64,
                intermediate_size=96,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=2,
                max_position_embeddings=48,
                vocab_size=301,
            )
            cls = tr.LlamaForCausalLM
        cfg._attn_implementation = impl
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(271828)
            return cls(cfg).eval().to("mps")

    def assert_logits(self, model, ids, actual):
        ref = model(input_ids=ids, use_cache=False).logits[:, -1]
        self.assertEqual(actual.shape, ref.shape)
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(torch.isfinite(actual).all())
        self.assertLess(float((actual - ref).norm() / ref.norm()), 5e-5)
        self.assertTrue(torch.equal(actual.argmax(-1), ref.argmax(-1)))

    @torch.inference_mode()
    def test_multiple_sequences(self):
        for family in ("gpt", "llama"):
            for impl in ("eager", "sdpa"):
                with self.subTest(family=family, impl=impl):
                    model = self.model(family, impl)
                    cpu = torch.random.get_rng_state()
                    mps = torch.mps.get_rng_state()
                    plan = capture_decoder(model, 24)
                    self.assertTrue(torch.equal(torch.random.get_rng_state(), cpu))
                    self.assertTrue(torch.equal(torch.mps.get_rng_state(), mps))
                    self.assertEqual(plan.alignment.attention_sites, 2)
                    self.assertGreater(plan.alignment.projections, 0)
                    total = 0
                    refresh = 0
                    for start in (3, 1, 9, 24):
                        ids = torch.arange(start, device="mps")[None] + start
                        x = ids.clone()
                        with patch.object(model, "forward", side_effect=AssertionError):
                            scores = plan.prefill(x)
                        x.zero_()
                        self.assert_logits(model, ids, scores)
                        for n in range(start + 1, 25):
                            token = scores.argmax(-1, keepdim=True)
                            ids = torch.cat((ids, token), 1)
                            with patch.object(
                                model, "forward", side_effect=AssertionError
                            ):
                                scores = plan.step(token)
                            token.zero_()
                            self.assertEqual(plan.length, n)
                            self.assert_logits(model, ids, scores)
                            total += 1
                            refresh += int(n in plan.alignment.refresh)
                    self.assertEqual(plan.refreshes, refresh)
                    self.assertEqual(plan.incremental, total - refresh)
                    self.assertGreater(plan.incremental, 0)
                    with self.assertRaises(Unsupported):
                        plan.step(ids[:, :1])

    @torch.inference_mode()
    def test_broadcast_bias_and_tile_boundary(self):
        net = self.model("alibi", "eager")
        plan = capture_decoder(net, 41)
        ids = torch.arange(30, device="mps")[None]
        self.assert_logits(net, ids, plan.prefill(ids))
        for i in range(11):
            token = torch.tensor([[i + 30]], device="mps")
            ids = torch.cat((ids, token), 1)
            self.assert_logits(net, ids, plan.step(token))
        self.assertEqual(plan.alignment.reduced_lengths, 0)
        self.assertEqual(plan.length, 41)
        self.assertEqual(plan.refreshes + plan.incremental, 11)

    @torch.inference_mode()
    def test_failure_after_cache_writes(self):
        model = self.model("llama", "sdpa")
        plan = capture_decoder(model, 20)
        ids = torch.tensor([[17, 19, 23, 29]], device="mps")
        plan.prefill(ids)
        initial = plan._bank.clone()
        for restart in (False, True):
            graph = (
                plan._prefill
                if restart or 5 in plan.alignment.refresh
                else plan._decode
            )
            fn = graph.program.forward

            def fail(*inputs):
                fn(*inputs)
                self.assertFalse(torch.equal(plan._bank, initial))
                raise RuntimeError("injected after KV writes")

            with (
                patch.object(graph.program, "forward", fail),
                self.assertRaisesRegex(RuntimeError, "injected"),
            ):
                if restart:
                    plan.prefill(ids + 3)
                else:
                    plan.step(ids[:, :1])
            self.assertTrue(torch.equal(initial, plan._bank))
            self.assertEqual(plan.length, 4)
            self.assertEqual(plan.refreshes + plan.incremental, 0)
        self.assert_logits(
            model, torch.cat((ids, ids[:, :1]), 1), plan.step(ids[:, :1])
        )

    @torch.inference_mode()
    def test_guarded_input(self):
        model = self.model("gpt", "eager")
        plan = capture_decoder(model, 8)
        ids = torch.arange(8, device="mps")[None]
        with self.assertRaises(Unsupported):
            plan.step(ids[:, :1])
        x = ids[:, ::2]
        self.assert_logits(model, x, plan.prefill(x))
        for token in (
            ids[:, 1:3],
            ids[:, :0],
            ids[:, :1].float(),
            ids[:, :1].cpu(),
            ids[:, :1] + 301,
            ids[:, :1] - 1,
            ids[:, :1].expand(2, -1),
        ):
            with self.assertRaises(Unsupported):
                plan.step(token)
            self.assertEqual(plan.length, 4)
        for invalid in (
            ids + 300,
            ids - 1,
            ids.expand(2, -1),
            torch.cat([ids, ids], 1),
        ):
            with self.assertRaises(Unsupported):
                plan.prefill(invalid)
            self.assertEqual(plan.length, 4)
        self.assert_logits(model, torch.cat((x, ids[:, :1]), 1), plan.step(ids[:, :1]))

    @torch.inference_mode()
    def test_capture_constraints(self):
        model = self.model("llama", "sdpa")
        for capacity in (True, 3, 49):
            with self.assertRaises(Unsupported):
                capture_decoder(model, capacity)
        with self.assertRaises(Unsupported):
            capture_decoder(model.train(), 8)
        model.eval()
        with (
            patch.object(model.config, "sliding_window", 4, create=True),
            self.assertRaises(Unsupported),
        ):
            capture_decoder(model, 8)
        with self.assertRaises(Unsupported):
            capture_decoder(model.half(), 8)
