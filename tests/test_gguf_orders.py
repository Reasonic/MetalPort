"""The streamed single-request benchmark must count the actual workload."""

import json
import unittest
from unittest.mock import patch

from validation.gguf.benchmark import digest, profile_flags
from validation.gguf.order_trials import compare, followup_stats
from validation.gguf.route_trials import compare as compare_routes
from validation.gguf.orders import (
    measure,
    order_prompt,
    paired_orders,
    read_completion,
    summarize,
)


class OrderBenchmark(unittest.TestCase):
    def test_exact_length(self):
        def request(route, params):
            if route == "apply-template":
                return {
                    "prompt": "User\n"
                    + params["messages"][0]["content"]
                    + "\nAssistant"
                }
            return {"tokens": list(params["content"].encode())}

        for length in (4096, 16384):
            ids = order_prompt(request, length)
            self.assertEqual(length, len(ids))
            self.assertTrue(bytes(ids).endswith(b"\nAssistant"))
            variants = order_prompt(request, length, followups=True)
            self.assertEqual(variants[-1], ids)
            self.assertEqual(len({digest(p) for p in variants}), 3)
            self.assertTrue(
                all(p[: length - 300] == ids[: length - 300] for p in variants)
            )

    def test_followups(self):
        previous = None

        def generate(request, prompt, count, *, reuse=False):
            nonlocal previous
            if reuse:
                self.assertNotEqual(previous, prompt)
            previous = prompt
            return dict(
                cache_n=int(reuse),
                prompt_n=len(prompt) - int(reuse),
                draft_n=0,
                predicted_n=count,
                first_s=1,
                wall_s=2,
                prompt_tps=2,
                decode_tps=3,
                tokens_sha256=digest(prompt),
                output_sha256="content",
            )

        with (
            patch(
                "validation.gguf.orders.order_prompt",
                return_value=[[1, 2], [1, 3], [1, 4]],
            ),
            patch("validation.gguf.orders.measure", side_effect=generate),
            patch("builtins.print"),
        ):
            pairs = paired_orders(None, 2, 3, 6, 2)["pairs"]
            self.assertEqual(len(pairs), 6)
            self.assertTrue(all(p["exact"] for p in pairs))
            record = dict(
                followups=True,
                repeats=2,
                tokens=3,
                lengths=[2],
                panels=[dict(length=2, pairs=pairs)],
            )
            self.assertEqual(followup_stats(record)[2]["speedup"], 1)
            with patch.dict(pairs[0]["reused"], cache_n=0, prompt_n=2):
                self.assertIsNone(followup_stats(record)[2]["speedup"])
            with (
                patch.dict(pairs[0]["reused"], tokens_sha256="other"),
                self.assertRaises(ValueError),
            ):
                followup_stats(record)
            with (
                patch.dict(pairs[0], exact=False),
                patch.dict(pairs[0]["reused"], tokens_sha256="other"),
            ):
                self.assertIsNone(followup_stats(record)[2]["speedup"])
            with self.assertRaises(ValueError):
                paired_orders(None, 2, 3, 4, 1)

    def test_stream(self):
        timings = dict(
            prompt_n=7,
            predicted_n=3,
            prompt_ms=1000.0,
            predicted_ms=1000.0,
            prompt_per_second=7.0,
            predicted_per_second=2.0,
        )

        def request(route, body, *, read_stream):
            self.assertEqual(route, "completion")
            self.assertTrue(body["stream"])
            self.assertFalse(body["cache_prompt"])
            lines = [
                b": keepalive\n",
                b"data: {}\n",
                b'data: {"tokens":[13]}\n',
                b'data: {"content":"ok","tokens":[14,15]}\n',
                b"data: "
                + json.dumps({"stop": True, "timings": timings}).encode()
                + b"\n",
            ]
            return read_stream(lines)

        with patch("validation.gguf.orders.perf_counter", side_effect=[4.0, 5.0, 6.0]):
            result = measure(request, list(range(7)), 3)
        self.assertEqual(result["first_s"], 1.0)
        self.assertEqual(result["wall_s"], 2.0)
        self.assertEqual(result["tokens_sha256"], digest([13, 14, 15]))
        with patch.dict(timings, draft_n=2, draft_n_accepted=1):
            result = measure(request, list(range(7)), 3, speculative=True)
            self.assertEqual(result["draft_n_accepted"], 1)
        with self.assertRaises(ValueError):
            read_completion(
                [b'data: {"tokens":[true]}\n', b'data: {"stop":true,"timings":{}}\n']
            )
        for field, value in (
            ("cache_n", 1),
            ("draft_n", 1),
            ("draft_n_accepted", 1),
            ("prompt_n", 6),
            ("predicted_n", 2),
            ("predicted_ms", 0),
        ):
            with (
                self.subTest(field=field),
                patch.dict(timings, {field: value}),
                self.assertRaises(ValueError),
            ):
                measure(request, list(range(7)), 3)
        with self.assertRaises(ValueError):
            read_completion([b'data: {"content":"partial"}\n', b"data: [DONE]\n"])

    def test_profiles(self):
        self.assertEqual(
            profile_flags("ub1024+nocp"),
            ["-ub", "1024", "--ctx-checkpoints", "0", "--cache-ram", "0"],
        )
        for name in ("plain+tb8", "nocp+nocp", "b4096+checkpoint512", "ub256+ub1024"):
            with self.assertRaises(ValueError):
                profile_flags(name)

    def test_independent_medians(self):
        rows = [
            dict(prompt_tps=x, decode_tps=y, first_s=z, wall_s=z + 1)
            for x, y, z in [(300, 5, 1), (200, 6, 3), (100, 4, 2)]
        ]
        self.assertEqual(
            summarize(rows), dict(prompt_tps=200, decode_tps=5, first_s=2, wall_s=3)
        )

    def test_selection(self):
        def record(name, elapsed):
            samples = [
                dict(
                    cache_n=0,
                    prompt_n=4096,
                    predicted_n=192,
                    tokens_sha256="ids",
                    output_sha256="text",
                    draft_n=0,
                    draft_n_accepted=0,
                    prompt_ms=1000 * (elapsed - 5),
                    predicted_ms=5000,
                    wall_s=elapsed,
                    first_s=elapsed - 5,
                    decode_tps=38.2,
                    prompt_tps=4096 / (elapsed - 5),
                )
                for _ in range(3)
            ]
            return dict(
                profile=name,
                options=profile_flags(name),
                greedy=True,
                lengths=[4096],
                panels=[dict(length=4096, input_sha256="prompt", samples=samples)],
                repeats=3,
                tokens=192,
                model="a",
                server_sha256="b",
                context=18432,
                cpu_ple=True,
            )

        runs = [record("plain", 12), record("nocp", 10), record("recheck", 11)]
        self.assertEqual(compare(runs)["recommended"], "nocp")
        self.assertEqual(compare(runs)["control"], "recheck")
        with self.assertRaises(ValueError):
            compare(runs[:-1])
        sample = runs[1]["panels"][0]["samples"][0]
        with patch.dict(sample, tokens_sha256="different"):
            self.assertEqual(compare(runs)["recommended"], "plain")
        for change in (dict(cache_n=1), dict(draft_n=2), dict(predicted_n=191)):
            with patch.dict(sample, change), self.assertRaises(ValueError):
                compare(runs)
        with patch.dict(runs[1], lengths=[4096, 16384]), self.assertRaises(ValueError):
            compare(runs)
        with patch.dict(runs[1], metal_sha256="other"), self.assertRaises(ValueError):
            compare(runs)

        controls = {
            k: dict(record("plain", 12), metal_sha256=k.rstrip("2"))
            for k in ("release", "release2", "stock", "stock2")
        }
        controls["test"] = dict(record("plain", 10), metal_sha256="variant")
        self.assertTrue(compare_routes(controls)["test"]["eligible"])
        with (
            patch.dict(controls["stock2"], metal_sha256="wrong"),
            self.assertRaises(ValueError),
        ):
            compare_routes(controls)
        with patch.dict(
            controls["test"]["panels"][0]["samples"][0], tokens_sha256="wrong"
        ):
            self.assertFalse(compare_routes(controls)["test"]["eligible"])
