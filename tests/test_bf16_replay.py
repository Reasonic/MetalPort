"""Regression tests for the batched, shape-aligned BF16 cache."""

import importlib.util
import unittest
from unittest.mock import patch

import torch

from metalport.graph import capture_decoder
from metalport.runtime import Unsupported


@unittest.skipUnless(
    torch.backends.mps.is_available() and importlib.util.find_spec("transformers"),
    "requires Transformers and MPS",
)
class BatchedReplay(unittest.TestCase):
    @staticmethod
    def model(family="llama"):
        import transformers as tr

        if family == "bloom":
            cfg = tr.BloomConfig(n_layer=2, hidden_size=128, n_head=4, vocab_size=301)
            cls = tr.BloomForCausalLM
        elif family == "gpt":
            cfg = tr.GPT2Config(
                n_layer=2,
                n_embd=128,
                n_head=4,
                n_positions=64,
                vocab_size=301,
                bos_token_id=0,
                eos_token_id=1,
            )
            cls = tr.GPT2LMHeadModel
        else:
            params = dict(
                hidden_size=128,
                intermediate_size=256,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=2,
                max_position_embeddings=64,
                vocab_size=301,
                bos_token_id=0,
                eos_token_id=1,
            )
            if family == "qwen":
                cls = tr.Qwen3ForCausalLM
                cfg = tr.Qwen3Config(**params, head_dim=32)
            else:
                cfg = tr.LlamaConfig(**params)
                cls = tr.LlamaForCausalLM
        cfg._attn_implementation = "eager" if family == "bloom" else "sdpa"
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(834281)
            return cls(cfg).eval().to("mps", dtype=torch.bfloat16)

    def check(self, net, ids, output):
        expected = net(input_ids=ids, use_cache=False).logits[:, -1]
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertEqual(output.shape, expected.shape)
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.equal(output.argmax(-1), expected.argmax(-1)))
        err = (output.float() - expected.float()).norm() / expected.float().norm()
        self.assertLess(float(err), 0.012)

    @torch.inference_mode()
    def test_dynamic_batches(self):
        for family in ("llama", "gpt", "bloom", "qwen"):
            with self.subTest(family=family):
                model = self.model(family)
                cpu = torch.random.get_rng_state()
                mps = torch.mps.get_rng_state()
                plan = capture_decoder(model, 35, max_batch=3)
                self.assertTrue(torch.equal(cpu, torch.random.get_rng_state()))
                self.assertTrue(torch.equal(mps, torch.mps.get_rng_state()))
                counts = [0, 0]
                for b, start in ((3, 4), (1, 1), (2, 8), (3, 33), (1, 35)):
                    ids = (
                        torch.arange(b * start, dtype=torch.long, device="mps").view(
                            b, start
                        )
                        + 3
                    )
                    source = ids.clone()
                    with patch.object(model, "forward", side_effect=AssertionError):
                        output = plan.prefill(source)
                    source.zero_()
                    self.check(model, ids, output)
                    self.assertEqual(plan._bank.size(2), b)
                    self.assertEqual(plan._bank.dtype, torch.bfloat16)
                    self.assertEqual(plan.alignment.attention_sites, 2)
                    tile_end = (max(plan.alignment.tiles) + b - 1) // b
                    self.assertTrue(
                        set(range(2, tile_end + 1)) <= set(plan.alignment.refresh)
                    )
                    for n in range(start + 1, 36):
                        token = output.argmax(-1, keepdim=True)
                        ids = torch.cat((ids, token), dim=1)
                        with patch.object(model, "forward", side_effect=AssertionError):
                            output = plan.step(token)
                        token.zero_()
                        counts[int(n in plan.alignment.refresh)] += 1
                        self.assertEqual(plan.length, n)
                        self.check(model, ids, output)
                    with self.assertRaises(Unsupported):
                        plan.step(ids[:, :1])
                self.assertEqual(counts, [plan.incremental, plan.refreshes])
                self.assertGreater(plan.incremental, plan.refreshes)

    @torch.inference_mode()
    def test_failed_resize_and_recovery(self):
        net = self.model()
        plan = capture_decoder(net, 24, max_batch=2)
        ids = torch.arange(10, dtype=torch.long, device="mps")[None]
        plan.prefill(ids)
        original = plan._bank
        contents = original.clone()
        previous = plan.alignment
        graph = plan._prefill.program
        fn = graph.forward

        def fail(*args):
            fn(*args)
            self.assertEqual(plan._bank.size(2), 2)
            self.assertTrue(bool(plan._bank.count_nonzero()))
            raise RuntimeError("injected after resized BF16 cache writes")

        with (
            patch.object(graph, "forward", fail),
            self.assertRaisesRegex(RuntimeError, "resized BF16"),
        ):
            plan.prefill(ids.expand(2, -1))
        self.assertIs(plan._bank, original)
        self.assertTrue(torch.equal(plan._bank, contents))
        self.assertIs(plan.alignment, previous)
        self.assertEqual(plan.length, 10)
        self.assertEqual((plan.incremental, plan.refreshes), (0, 0))
        for invalid in (ids[:, :1].expand(2, 1), ids[:, :2], ids[:, :1] - 1):
            with self.assertRaises(Unsupported):
                plan.step(invalid)
        with self.assertRaises(Unsupported):
            plan.prefill(ids.expand(3, -1))
        self.check(net, torch.cat((ids, ids[:, :1]), 1), plan.step(ids[:, :1]))
        other = ids.expand(2, -1)
        self.check(net, other, plan.prefill(other))

    @torch.inference_mode()
    def test_configuration_guards(self):
        net = self.model()
        for n in (False, 0, -1, 1.0, None):
            with self.assertRaises(Unsupported):
                capture_decoder(net, 16, max_batch=n)
        with self.assertRaises(Unsupported):
            capture_decoder(net.float(), 16, max_batch=2)
        with self.assertRaises(Unsupported):
            capture_decoder(net.half(), 16, max_batch=2)
        net.bfloat16()
        net.lm_head.float()
        with self.assertRaises(Unsupported):
            capture_decoder(net, 16)
        net.bfloat16()
        with (
            patch.object(net.config, "sliding_window", 4, create=True),
            self.assertRaises(Unsupported),
        ):
            capture_decoder(net, 16)
        ids = torch.arange(5, device="mps", dtype=torch.long)[None]
        plan = capture_decoder(net, 16)
        self.check(net, ids, plan.prefill(ids))
        with self.assertRaises(Unsupported):
            plan.prefill(ids.expand(2, -1))
