"""Coverage and exactness checks for sampled GPU profiles."""

from copy import deepcopy
import unittest

from validation.gguf.trace_report import aggregate, verify
from validation.gguf.prefill_trials import compare


def lines():
    for graph in range(4, 17, 4):
        yield f"MPAUDIT {graph - 1} 0 6 6 MUL_MAT_ID~SWIGLU+FLASH_ATTN_EXT"
        # Completion callbacks can arrive out of order.
        yield f"MPTRACE {graph} 4 6 6 FLASH_ATTN_EXT FLASH_ATTN_EXT 64x32 1.500000"
        yield f"MPTRACE {graph} 0 3 6 other MUL_MAT_ID~SWIGLU 4x8 0.500000"
        yield f"MPTRACE {graph} 3 4 6 other EMPTY - 0.000000"


class TraceTests(unittest.TestCase):
    def test_totals(self):
        r = aggregate(["info", *lines()])
        self.assertEqual(r["total_ms"], 8.0)
        self.assertEqual(r["graphs"]["4"]["ms"]["other"], 0.5)
        self.assertEqual(r["normal_schedule"]["3"]["encodes"]["MUL_MAT_ID~SWIGLU"], 1)
        self.assertEqual(r["costs"][1]["buffers"], 4)
        self.assertEqual(r["costs"][1]["total_pct"], 25)
        self.assertEqual(r["costs"][1]["group_pct"], 100)

    def test_incomplete_and_overlapping(self):
        good = list(lines())
        for bad in (
            good[1:],
            good[:-1],
            good[4:],
            good + [good[0]],
            good + [good[2]],
            [s.replace("4 6 6", "4 6 8") for s in good],
            [s.replace("3 4 6", "2 4 6") for s in good],
            [s.replace("3 4 6", "4 5 6") for s in good],
        ):
            with self.assertRaises(ValueError):
                aggregate(bad)

    def test_invalid_times(self):
        for value in ("inf", "-1", "nan", "0"):
            with self.assertRaises(ValueError):
                aggregate(s.replace("0.500000", value) for s in lines())

    def test_fresh_reference(self):
        row = dict(
            first_s=1,
            wall_s=2,
            cache_n=0,
            draft_n=0,
            draft_n_accepted=0,
            prompt_n=8192,
            predicted_n=192,
            prompt_ms=1000,
            predicted_ms=1000,
            tokens_sha256="tokens",
            output_sha256="output",
            prompt_tps=8192,
            decode_tps=191,
        )
        ref = dict(
            server_sha256="s",
            model="m",
            metal_sha256="a",
            cpu_ple=True,
            lengths=[8192],
            context=10240,
            greedy=True,
            tokens=192,
            repeats=3,
            profile="plain",
            options=[],
            panels=[
                dict(
                    length=8192,
                    input_sha256="prompt",
                    warmup=row.copy(),
                    samples=[row.copy() for _ in range(3)],
                )
            ],
        )
        record = deepcopy(ref)
        record["metal_sha256"] = "b"
        verify(record, ref)
        self.assertIn("staged", compare({"packed": ref, "staged": record})["8192"])
        for key, value in (
            ("cache_n", 5),
            ("tokens_sha256", "x"),
            ("output_sha256", "x"),
            ("draft_n", 1),
            ("predicted_n", 180),
        ):
            bad = deepcopy(record)
            bad["panels"][0]["warmup"][key] = value
            with self.assertRaises(ValueError):
                verify(bad, ref)
            with self.assertRaises(ValueError):
                compare({"packed": ref, "staged": bad})
