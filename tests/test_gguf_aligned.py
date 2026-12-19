"""The prefix checkpoint must never replace the actual question."""

import unittest
from unittest.mock import patch

from validation.gguf.aligned import (
    checkpoint,
    prepare,
    run_group,
    user_prompts,
    verify_group,
)
from validation.gguf.aligned_trials import summarize
from validation.gguf.benchmark import profile_flags


class AlignedReuse(unittest.TestCase):
    def setUp(self):
        prefix = [7] * 4000
        self.prompts = [prefix + [i] * n for i, n in enumerate([96, 95, 96])]

    def test_alignment(self):
        self.assertEqual(checkpoint(self.prompts), 3072)
        self.assertEqual(checkpoint(self.prompts, logical=True), 2048)
        self.assertEqual(checkpoint(self.prompts, 1024), 2048)
        self.assertEqual(checkpoint([self.prompts[0]]), 0)
        self.assertEqual(checkpoint([[1, 2], [1, 3]]), 0)
        self.prompts[1][2000] = 4
        self.assertEqual(checkpoint(self.prompts), 1536)
        with self.assertRaises(ValueError):
            checkpoint(self.prompts, 777)

    def test_roles(self):
        def request(route, params):
            if route == "apply-template":
                (message,) = params["messages"]
                self.assertEqual(message["role"], "user")
                return {"prompt": message["content"]}
            return {"tokens": list(params["content"])}

        self.assertEqual(
            user_prompts(request, "data", ["a", "bc"]),
            [list("data\n\na"), list("data\n\nbc")],
        )

    def test_preparation(self):
        def request(route, params):
            self.assertEqual(route, "completion")
            self.assertEqual(params["prompt"][:3072], [7] * 3072)
            self.assertEqual(params["prompt"][3072:], [7, 7, 7, 7])
            self.assertEqual(params["n_predict"], 1)
            return {"timings": dict(cache_n=3072, prompt_n=4, predicted_n=1)}

        self.prompts[0][3072] = 9
        self.assertEqual(prepare(request, self.prompts[0], 3072, reuse=True), 3072)
        self.assertEqual(self.prompts[0][3072], 9)
        with self.assertRaises(ValueError):
            prepare(request, self.prompts[0], 3072, reuse=False)

    def test_fallback(self):
        calls = []

        def generate(request, prompt, *, reuse):
            calls.append((prompt, reuse))
            return {"cache_n": (3072 if len(calls) == 1 else 3071) if reuse else 0}

        with patch("validation.gguf.aligned.prepare", side_effect=[0, 3072, 3071]):
            rows = list(run_group(None, self.prompts, generate))
        self.assertEqual(
            calls,
            [
                (self.prompts[i], reuse)
                for i, reuse in [(0, True), (1, True), (1, False), (2, False)]
            ],
        )
        self.assertEqual([r["retry"] for r in rows], [False, True, False])
        self.assertEqual([r["answer"]["cache_n"] for r in rows], [3072, 0, 0])

    def test_scoring(self):
        cold = dict(
            tokens_sha256="ids",
            output_sha256="text",
            cache_n=0,
            prompt_n=4096,
            predicted_n=192,
            wall_s=12,
        )
        hot = dict(cold, cache_n=3072, prompt_n=1024, wall_s=6)
        controls = [[cold, cold]]
        groups = [[dict(answer=hot, elapsed_s=13), dict(answer=hot, elapsed_s=7)]]
        self.assertEqual(summarize(controls, groups)["speedup"], 24 / 20)
        for change in (
            dict(tokens_sha256="changed"),
            dict(output_sha256="changed"),
            dict(cache_n=0, prompt_n=4096),
        ):
            with patch.dict(hot, change):
                self.assertIsNone(summarize(controls, groups)["speedup"])
        for change in (dict(predicted_n=100), dict(prompt_n=100), dict(wall_s=8)):
            with patch.dict(hot, change), self.assertRaises(ValueError):
                summarize(controls, groups)
        with self.assertRaises(ValueError):
            summarize(controls, [[groups[0][0]]])

    def test_chain_requires_natural_boundary(self):
        def generate(request, prompt, *, reuse):
            return {"cache_n": 3580 if reuse else 0}

        rows = list(run_group(None, self.prompts, generate, chain=True))
        self.assertEqual([r["answer"]["cache_n"] for r in rows], [0, 3580, 3580])
        self.assertEqual([r["prime"] for r in rows], [True, False, False])
        prompts = self.prompts[1:] + self.prompts[:1]
        with patch(
            "validation.gguf.aligned.prepare", side_effect=[0, 3072, 3072]
        ) as probe:
            rows = list(run_group(None, prompts, generate, chain=True))
            self.assertEqual(probe.call_count, 3)
            self.assertTrue(all(r["retry"] for r in rows))

    def test_chain_retries_only_once(self):
        calls = []

        def generate(request, prompt, *, reuse):
            calls.append(reuse)
            return {"cache_n": 3579 if reuse else 0}

        rows = list(run_group(None, self.prompts, generate, chain=True))
        self.assertEqual(calls, [False, True, False, False])
        self.assertEqual([r["retry"] for r in rows], [False, True, False])

    def test_verification_substitutes_fresh_on_token_mismatch(self):
        def generate(request, prompt, *, reuse):
            self.assertFalse(reuse)
            return dict(cache_n=0, tokens=2, text="hello", token_hash="correct")

        answer = dict(generate(None, None, reuse=False), cache_n=3580)
        results = [dict(answer=answer), dict(answer=dict(answer, token_hash="other"))]
        rows = list(verify_group(None, self.prompts[:2], generate, results))
        self.assertEqual([r["exact"] for r in rows], [True, False])
        self.assertEqual(rows[-1]["answer"]["token_hash"], "correct")
        self.assertEqual(rows[-1]["answer"]["cache_n"], 0)

    def test_profiles(self):
        self.assertEqual(
            profile_flags("ub768+mtp4+p25")[-2:], ["--spec-draft-p-min", "0.25"]
        )
        self.assertEqual(profile_flags("mtp3+p75")[-1], "0.75")
        for profile in ("mtp4+adaptive+p25", "ngram+p75", "p25", "ub1536+ub768"):
            with self.assertRaises(ValueError):
                profile_flags(profile)
