"""Checks for opt-in tiled copies, verifier attribution, and timing comparisons."""

import argparse
import json
import unittest
from unittest.mock import patch
from pathlib import Path

from metalport.gguf import backend, build_tiled, cli
from validation.gguf.tiled_report import compare, counts
from validation.gguf.verify_phase_report import summarize


class TiledTests(unittest.TestCase):
    def test_opt_in(self):
        parser = argparse.ArgumentParser()
        cli.arguments(parser)
        for action in ("run", "benchmark"):
            args = [action, "--backend", "tmp", "--model", "m"]
            args += ["--prompt", "test"] if action == "run" else ["--output", "out"]
            self.assertEqual(parser.parse_args(args).variant, "packed")
            self.assertEqual(
                parser.parse_args([*args, "--variant", "tiled"]).variant, "tiled"
            )
        self.assertIn("tiled", backend.VARIANTS)

    def test_patch_scope(self):
        anchor = "    const int nw0 = nrptg == 1 ? (nk0 + nth - 1)/nth : 1;"
        raw = {
            build_tiled.HOST: f"{anchor}\nint ggml_metal_op_cpy() {{\n{anchor}\n}}\n{anchor}",
            build_tiled.COPY: "",
        }
        with patch.object(
            build_tiled.build_vector, "patch_sources", side_effect=lambda r, m: r.copy()
        ) as build:
            for mode in ("packed", "staged", "vector"):
                self.assertEqual(build_tiled.patch_sources(raw, mode), raw)
                self.assertEqual(build.call_args.args[1], mode)
            src = build_tiled.patch_sources(raw, "tiled")
            self.assertEqual(build.call_args.args[1], "packed")
            host = src[build_tiled.HOST]
            self.assertEqual(host.count("kernel_mp_tile_copy"), 1)
            self.assertEqual(host.count(anchor), 3)
            self.assertNotIn("MP_TRACE_COPY", host)
            self.assertIn("constexpr uint side = 16;", src[build_tiled.COPY])
            with self.assertRaises(ValueError):
                build_tiled.tile_copy(raw, 8)

    def test_shape_trace(self):
        self.assertEqual(counts(["MP_TILE_COPY 65 125 1 2"] * 3), {"65x125x1x2": 3})
        for s in ("bad", "0 65 1 2", "65 65 1 0", "64 64 1000 1000"):
            with self.assertRaises(ValueError):
                counts(["MP_TILE_COPY " + s])

    def test_intervals(self):
        head = "MPPHASE 29 4 4 4 3"
        row = "MPTRACE 29 0 2 3 FLASH_ATTN_EXT FLASH_ATTN_EXT 256x16x4x1 0.2"
        last = "MPTRACE 29 2 3 3 other CONT 8192x4x1x1 0.125"
        item = summarize([head, last, row])["verification/4"]
        self.assertAlmostEqual(item["mean_total_ms"], 0.325)
        self.assertEqual(item["mean_ms"]["copy 8192x4x1x1"], 0.125)
        for bad in (
            [head, row],
            [head, last],
            [head, row, row, last],
            [head, last, row.replace("0.2", "nan")],
            [head, last, row.replace("16x4", "16x1")],
            [head, head, row, last],
        ):
            with self.assertRaises(ValueError):
                summarize(bad)

    def test_identical_direct_reference(self):
        saved = (
            Path(__file__).resolve().parents[1]
            / "evidence/qwen4/verification-draft.json"
        )
        a = json.loads(saved.read_text())["runs"][0]
        b = dict(a, metal_sha256="another")
        self.assertEqual(compare(a, b)["prompt_ratio"], 1)
        for bad in (
            a,
            dict(b, common_sha256="other"),
            dict(b, text_exact=False),
            dict(b, sample=dict(b["sample"], draft_n_accepted=0)),
        ):
            with self.assertRaises(ValueError):
                compare(a, bad)

    def test_unmasked_target_coverage(self):
        from validation.gguf.verify_selected_report import server_count, target_count

        head = "MP_Q6_TARGET 2048 248320 4 0"
        log = f"{head}\nnew prompt,\n{head}\n{head}"
        row = {"graph_widths": {"4": 2, "3": 1}}
        self.assertEqual(server_count(row, log), {"4": 2})
        for bad in (
            log + log,
            log.replace("4 0", "4 65536"),
            log.replace("248320", "65536"),
            log.replace("4 0", "2 0"),
            log + "\n" + head,
            log.replace("new prompt,", ""),
        ):
            with self.assertRaises(ValueError):
                server_count(row, bad)
        with self.assertRaises(ValueError):
            target_count("", {})
