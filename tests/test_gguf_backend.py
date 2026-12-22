"""User-facing GGUF runner, quality gates, and isolated build checks."""

import argparse
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
from textwrap import indent
import unittest
from unittest.mock import patch

from metalport.gguf import cli, backend, benchmark, build_vector, orders


def record(stock):
    row = dict(
        prompt_n=16384,
        predicted_n=192,
        draft_n=0,
        draft_n_accepted=0,
        cache_n=0,
        tokens_sha256="a" * 64,
        output_sha256="b" * 64,
        prompt_ms=20000,
        predicted_ms=5000,
        prompt_tps=400 if stock else 800,
        decode_tps=35,
        first_s=40 if stock else 20,
        wall_s=45 if stock else 25,
    )
    panel = dict(
        input_sha256="c" * 64,
        length=16384,
        warmup=dict(row, prompt_tps=1),
        samples=[dict(row) for _ in range(3)],
    )
    return dict(
        server_sha256=backend.SERVER,
        metal_sha256=backend.STOCK if stock else "d" * 64,
        model="model.gguf",
        tokens=192,
        lengths=[16384],
        repeats=3,
        profile=backend.PROFILE,
        options=benchmark.profile_flags(backend.PROFILE),
        greedy=True,
        cpu_ple=True,
        context=18432,
        panels=[panel],
    )


class Backend(unittest.TestCase):
    def test_vector_only_changes_recurrent_loop(self):
        path = Path(build_vector.__file__).with_name("delta_rows.metal")
        source = indent(path.read_text(), "    ")
        key = build_vector.DELTA
        with patch.object(
            build_vector.staged, "patch_sources", side_effect=lambda raw, _: raw.copy()
        ) as build:
            for variant in ("packed", "staged"):
                self.assertEqual(
                    build_vector.patch_sources({key: source}, variant)[key], source
                )
                self.assertEqual(build.call_args.args[1], variant)
            shader = build_vector.patch_sources({key: source}, "vector")[key]
            self.assertEqual(build.call_args.args[1], "staged")
            self.assertIn("scores*scale", shader)
            self.assertEqual(shader.count("simd_sum("), source.count("simd_sum("))
            for marker in ("const float4 qt =", "device float * final_state"):
                self.assertIn(marker, shader)
            self.assertEqual(
                shader.split("const float4 qt =")[0],
                source.split("const float4 qt =")[0],
            )
            self.assertEqual(
                shader.split("device float * final_state")[1],
                source.split("device float * final_state")[1],
            )
            with self.assertRaises(ValueError):
                build_vector.patch_sources({key: source}, "unroll")

    def test_replay_and_layout_checks(self):
        root = Path(__file__).resolve().parents[1] / "evidence/qwen4"
        layouts = json.loads((root / "metalport-layouts.json").read_text())
        self.assertEqual(layouts["replay"]["failures"], {})
        self.assertEqual(len(layouts["replay"]["outputs"]), 9)
        self.assertEqual(set(layouts["reorder"]["failures"]), {"cast"})

    def test_transfer_evidence(self):
        root = Path(__file__).resolve().parents[1] / "evidence/qwen4"
        data = json.loads((root / "metalport-transfer.json").read_text())
        count = 0
        for name, runs in data.items():
            builds = runs["builds"]
            self.assertEqual(builds["stock"]["metal_sha256"], backend.STOCK)
            for variant, build in builds.items():
                self.assertEqual(
                    build["replay"],
                    name.endswith("-replay-context") and variant != "stock",
                )
                for n in ("512", "2048"):
                    panel = build["panels"][n]
                    ref = builds["stock"]["panels"][n]
                    self.assertEqual(panel["input_sha256"], ref["input_sha256"])
                    self.assertEqual(len(panel["samples"]), 3)
                    for row in [panel["warmup"], *panel["samples"]]:
                        for key in ("tokens_sha256", "output_sha256"):
                            self.assertEqual(row[key], ref["warmup"][key])
                        self.assertEqual(row["prompt_n"], int(n))
                        self.assertEqual(row["predicted_n"], 64)
                        self.assertFalse(row["cache_n"])
                        if variant != "stock":
                            count += 1
        self.assertEqual(count, 80)

    def test_packaged_evidence(self):
        root = Path(__file__).resolve().parents[1] / "evidence/qwen4"
        for name, mode in (
            ("16k", "packed"),
            ("32k", "packed"),
            ("vector-16k", "vector"),
        ):
            with self.subTest(name=name):
                pair = json.loads((root / f"metalport-{name}.json").read_text())
                self.assertEqual(len(pair["model_sha256"]), 2)
                runs = pair["runs"]
                self.assertEqual(
                    cli.compare(runs["stock"], runs[mode]), pair["summary"]
                )

    def test_prompt_and_response_agree_across_long_prompt_screens(self):
        root = Path(__file__).resolve().parents[1] / "evidence/qwen4"
        pair = json.loads((root / "metalport-16k.json").read_text())
        control = pair["runs"]["stock"]["panels"][0]
        for name in ("vector-16k", "batches"):
            report = json.loads((root / f"metalport-{name}.json").read_text())
            self.assertEqual(report["model_sha256"], pair["model_sha256"])
            panel = (
                report["runs"]["vector"]["panels"][0] if "runs" in report else report
            )
            self.assertEqual(panel["input_sha256"], control["input_sha256"])
            for sample in panel["samples"]:
                for key in (
                    "tokens_sha256",
                    "output_sha256",
                    "cache_n",
                    "predicted_n",
                    "prompt_n",
                ):
                    self.assertEqual(sample[key], control["warmup"][key])

    def test_comparison(self):
        stock, modified = record(True), record(False)
        result = cli.compare(stock, modified)
        self.assertTrue(result["exact"])
        self.assertEqual(result["prompt_speedup"], 2)
        self.assertEqual(result["first_token_saved_s"], 20)
        for change in (
            dict(draft_n=1),
            dict(cache_n=1),
            dict(tokens_sha256="other"),
            dict(output_sha256="other"),
            dict(prompt_n=16383),
            dict(predicted_n=191),
            dict(prompt_tps=float("nan")),
            dict(wall_s=1),
        ):
            for row in (
                modified["panels"][0]["warmup"],
                modified["panels"][0]["samples"][2],
            ):
                with (
                    self.subTest(change=change),
                    patch.dict(row, change),
                    self.assertRaises(ValueError),
                ):
                    cli.compare(stock, modified)
        for change in (
            dict(context=2048),
            dict(repeats=1),
            dict(metal_sha256=backend.STOCK),
            dict(model="other"),
            dict(server_sha256="other"),
            dict(profile="plain"),
            dict(options=[]),
            dict(cpu_ple=False),
            dict(greedy=False),
            dict(source_sha256="unexpected"),
        ):
            with patch.dict(modified, change), self.assertRaises(ValueError):
                cli.compare(stock, modified)
        for change in (dict(samples=[]), dict(input_sha256="other")):
            with (
                patch.dict(modified["panels"][0], change),
                self.assertRaises(ValueError),
            ):
                cli.compare(stock, modified)

    def test_shards(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d) / f"q-{i:05d}-of-00002.gguf" for i in (1, 2)]
            paths[0].write_bytes(b"one")
            with self.assertRaises(FileNotFoundError):
                backend.model_hashes(paths[0])
            paths[1].write_bytes(b"two")
            self.assertEqual(
                backend.model_hashes(paths[0]), [backend.sha(f) for f in paths]
            )
            with self.assertRaises(ValueError):
                backend.model_hashes(paths[1])

    def test_paired_runner(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = argparse.Namespace(
                model=root / "q.gguf",
                output=root / "out.json",
                variant="packed",
                source_file=None,
                length=16384,
                repeats=3,
                optimized_first=True,
            )
            args.model.write_bytes(b"fixture")
            with (
                patch.object(cli, "binary", side_effect=lambda _, n: n),
                patch.object(
                    orders,
                    "run_panel",
                    side_effect=lambda ctx, *args: record(ctx.server == "stock"),
                ),
                redirect_stdout(io.StringIO()),
            ):
                cli.paired(args)
                with self.assertRaises(ValueError):
                    cli.paired(args)
            report = json.loads(args.output.read_text())
            self.assertEqual(report["order"], ["packed", "stock"])
            self.assertTrue(report["summary"]["exact"])
            self.assertEqual(report["model_sha256"], [backend.sha(args.model)])

    def test_no_output_on_drift(self):
        args = argparse.Namespace(
            file=None,
            prompt="hello",
            variant="staged",
            verify=True,
            tokens=10,
            context=2048,
            model=Path(__file__),
            backend=Path("."),
        )
        ref = ([1], [2], "ok")
        for other in (([3], [2], "ok"), ([1], [3], "ok"), ([1], [2], "bad")):
            out = io.StringIO()
            with (
                patch.object(backend, "_complete", side_effect=[ref, other]),
                redirect_stdout(out),
                self.assertRaises(ValueError),
            ):
                cli.run(args)
            self.assertEqual(out.getvalue(), "")
        with patch.object(backend, "_complete", return_value=ref) as call:
            self.assertEqual(
                backend.generate(__file__, "hello", backend=".", verify=True), "ok"
            )
            self.assertEqual(call.call_count, 2)

    def test_run_panel(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "r.json"
            exe = Path(d) / "server"
            exe.write_bytes(b"fixture")
            args = argparse.Namespace(
                server=exe,
                model=Path("q.gguf"),
                profile=backend.PROFILE,
                cpu_ple=True,
                tokens=192,
                lengths=[16384],
                repeats=3,
                followups=False,
                context=18432,
                out=dest,
            )
            row = record(True)["panels"][0]["samples"][0]
            with (
                patch.object(orders, "server") as proc,
                patch.object(orders.subprocess, "run") as version,
                patch.object(orders, "order_prompt", return_value=[1]),
                patch.object(orders, "measure", return_value=row) as measure,
                redirect_stdout(io.StringIO()),
            ):
                version.return_value.stdout = "b13044"
                version.return_value.stderr = ""
                proc.return_value.__enter__.return_value = (None, 0)
                result = orders.run_panel(
                    args,
                    None,
                    benchmark.profile_flags(args.profile),
                    dest.with_suffix(".log"),
                )
            self.assertEqual(result, json.loads(dest.read_text()))
            self.assertEqual(measure.call_count, 4)
            self.assertFalse(measure.call_args.kwargs["speculative"])
