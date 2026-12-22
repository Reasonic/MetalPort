"""Checks for isolated short-column and draft-only experiments."""

import unittest

from validation.gguf.build_k_locality import remap
from validation.gguf.check_verified_mtp import draft_trace


class DraftChecks(unittest.TestCase):
    def test_every_grid_cell_once(self):
        for tile in (1, 16, 128):
            for width in (1, 2, 3, 4, 6, 8):
                for groups in (129, 2048):
                    cells = {(x, y) for x in range(groups) for y in range(width)}
                    self.assertEqual(
                        {remap(x, y, groups, width, tile) for x, y in cells}, cells
                    )
                    if width not in (2, 4, 8) or groups % (tile * width):
                        self.assertTrue(
                            all(
                                remap(x, y, groups, width, tile) == (x, y)
                                for x, y in cells
                            )
                        )

    def test_only_request_work_counts(self):
        logs = """MP_DRAFT_HEAD 16384 248320
new prompt, n_tokens=1024
MP_DRAFT_SKIP 0 256
MP_DRAFT_SKIP 256 512
MP_DRAFT_HEAD 65536 248320
statistics draft-mtp: sample dur(b,g,a) = 0.1, 125.75, 0.01 ms"""
        r = draft_trace(logs, 65536, 768)
        self.assertEqual(r["draft_head_calls"], 1)
        self.assertEqual(r["draft_ms"], 125.75)
        self.assertEqual(r["draft_head_shapes"], [(65536, 248320)])
        for invalid in (
            logs + logs,
            logs.replace("256 512", "250 512"),
            logs.replace("256 512", "257 512"),
            logs.replace("256 512", "256 0"),
            logs.replace("65536", "32768"),
            logs.replace("65536 248320", "65536 65536"),
            logs.replace("new prompt,", ""),
        ):
            with self.assertRaises(ValueError):
                draft_trace(invalid, 65536, 768)
        for limit, start in [(65536, 0), (0, 768), (16384, 768), (65536, 767)]:
            with self.assertRaises(ValueError):
                draft_trace(logs, limit, start)

    def test_warmup_cannot_pass_coverage(self):
        logs = "MP_DRAFT_HEAD 32768 248320\nnew prompt, n_tokens=1024"
        with self.assertRaises(ValueError):
            draft_trace(logs, 32768, 0)
        self.assertEqual(draft_trace(logs, 0, 0)["draft_head_calls"], 0)


class ReportChecks(unittest.TestCase):
    @staticmethod
    def runs():
        from validation.gguf.draft_report import IDENTITY, backend

        control = dict(
            {k: "same" for k in IDENTITY},
            profile=backend.PROFILE,
            context=3072,
            graph_trace_requested=True,
            first_mismatch_1based=0,
            text_exact=True,
            graph_widths={},
            draft_rows_requested=0,
            draft_start=0,
            draft_head_calls=0,
            draft_head_shapes=[],
            sample=dict(
                tokens_sha256="same",
                output_sha256="same",
                prompt_n=1024,
                cache_n=0,
                predicted_n=101,
                draft_n_accepted=0,
                draft_n=0,
                wall_s=4.1,
                first_s=2.1,
                prompt_tps=512,
                decode_tps=50,
                prompt_ms=2000,
                predicted_ms=2000,
            ),
        )
        candidate = dict(
            control,
            profile=backend.PROFILE + "+mtp3",
            graph_widths={"4": 30},
            draft_ms=200,
            draft_rows_requested=65536,
            draft_head_calls=91,
            draft_head_shapes=[[65536, 248320]],
            sample=dict(
                control["sample"],
                draft_n=90,
                draft_n_accepted=70,
                wall_s=3.1,
                decode_tps=100,
                predicted_ms=1000,
            ),
        )
        return control, candidate

    def test_compare(self):
        from validation.gguf.draft_report import report

        a, b = self.runs()
        result = report([a, b, b, a] * 2 + [a, b], pairs=True)
        self.assertAlmostEqual(
            result["alternating_pairs"]["same"]["median_savings_pct"], 100 / 4.1
        )
        estimates = next(
            v["estimates_at_90_tps"]
            for v in result["summary"]["same"].values()
            if "estimates_at_90_tps" in v
        )
        self.assertEqual(estimates[0]["free_draft_tps"], 125)
        for order in (
            [a, b] * 5,
            [a, b, b, a] * 2,
            [b, a, a, b] * 2 + [dict(b, draft_start=5), a],
        ):
            with self.assertRaises(ValueError):
                report(order, pairs=True)

    def test_refuse_mismatches(self):
        from validation.gguf.draft_report import report

        a, b = self.runs()
        for bad in (
            dict(b, common_sha256="other"),
            dict(b, first_mismatch_1based=10),
            dict(b, text_exact=False),
            dict(b, draft_head_calls=0),
            dict(b, graph_widths={}),
            dict(b, graph_widths={"3": 30}),
            dict(b, graph_widths={"6": 18}),
            dict(b, draft_ms=1000),
            *[
                dict(b, sample=dict(b["sample"], **{key: value}))
                for key, value in (
                    ("tokens_sha256", "different"),
                    ("output_sha256", "different"),
                    ("cache_n", 1),
                    ("wall_s", float("nan")),
                    ("prompt_tps", 1600),
                )
            ],
        ):
            with self.assertRaises(ValueError):
                report([a, bad])
        with self.assertRaises(ValueError):
            report([b])


class TicketChecks(unittest.TestCase):
    def test_exact_length_and_question(self):
        from validation.gguf.verification_fixture import tickets_prompt

        def request(route, body):
            if route == "apply-template":
                return dict(prompt=body["messages"][0]["content"] + "<answer>")
            self.assertEqual(route, "tokenize")
            self.assertFalse(body["add_special"])
            return dict(tokens=list(map(ord, body["content"])))

        result = tickets_prompt(request, 4096)
        self.assertEqual(len(result), 4096)
        text = "".join(map(chr, result))
        for part in ("การ", "商品", "订单", "<answer>"):
            self.assertIn(part, text)
        self.assertNotIn("TICKET_LIST_HERE", text)
        self.assertTrue(text.endswith("<answer>"))
        with self.assertRaises(ValueError):
            tickets_prompt(request, 10)
