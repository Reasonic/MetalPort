"""Fail closed on unequal long prompts or unequal greedy results."""

from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from validation.gguf import build_locality_v11 as locality
from validation.gguf import build_joint_v12 as joint
from validation.gguf.build_prefill import patch_sources
from validation.gguf.build_pair_v7 import iq4_pairs
from validation.gguf.build_tiles_v8 import OFFSETS, dense_tiles
from validation.gguf.orders import source_prompt
from validation.gguf import check_prefill, check_sparse, time_fusion
from validation.gguf.prefill_trials import compare, pair_dispatches, profile_times


def controls():
    row = dict(
        first_s=2,
        wall_s=3,
        cache_n=0,
        draft_n=0,
        draft_n_accepted=0,
        prompt_n=8192,
        predicted_n=192,
        prompt_ms=2000,
        predicted_ms=1000,
        tokens_sha256="tokens",
        output_sha256="output",
        prompt_tps=4096,
        decode_tps=191,
    )
    panel = dict(
        length=8192,
        input_sha256="prompt",
        warmup=row,
        samples=[row.copy() for _ in range(3)],
    )
    return {
        name: dict(
            server_sha256="server",
            model="model",
            metal_sha256=name,
            cpu_ple=True,
            lengths=[8192],
            context=18432,
            greedy=True,
            tokens=192,
            repeats=3,
            profile="plain",
            options=[],
            panels=[deepcopy(panel)],
        )
        for name in ("release", "stock", "grouped")
    }


class PrefillTests(unittest.TestCase):
    def test_median_ignores_warmup_and_uses_faster_control(self):
        data = controls()
        for name, durations in (("stock", [2, 1.5, 1.5]), ("grouped", [1, 1, 2])):
            for row, t in zip(data[name]["panels"][0]["samples"], durations):
                row["first_s"] = t
        report = compare(data)["8192"]
        self.assertEqual(report["grouped"]["first_s"], 1)
        self.assertAlmostEqual(report["first_s_reduction_vs_best_control"], 1 / 3)

    def test_matched_work_only(self):
        for key, bad in [
            ("tokens_sha256", "changed"),
            ("output_sha256", "changed"),
            ("cache_n", 1),
            ("prompt_n", 8191),
            ("draft_n", 1),
            ("first_s", float("nan")),
            ("wall_s", float("inf")),
        ]:
            for warm in (True, False):
                data = controls()
                panel = data["grouped"]["panels"][0]
                (panel["warmup"] if warm else panel["samples"][1])[key] = bad
                with self.subTest(key=key, warm=warm), self.assertRaises(ValueError):
                    compare(data)

    def test_backend_and_inputs(self):
        for key, value in (
            ("metal_sha256", "stock"),
            ("server_sha256", "different"),
            ("context", 12000),
        ):
            data = controls()
            data["grouped"][key] = value
            with self.assertRaises(ValueError):
                compare(data)
        data = controls()
        data["stock"]["panels"][0]["input_sha256"] = "changed"
        with self.assertRaises(ValueError):
            compare(data)

    def test_optimized_comparison(self):
        data = controls()
        del data["stock"]
        data["optimized"] = data.pop("release")
        data["optimized"]["metal_sha256"] = "optimized"
        for row in data["optimized"]["panels"][0]["samples"]:
            row["first_s"] = 1
        self.assertEqual(
            compare(data)["8192"]["first_s_reduction_vs_best_control"], 0.5
        )
        data["optimized"]["panels"][0]["warmup"]["tokens_sha256"] = "other"
        with self.assertRaises(ValueError):
            compare(data)

    def test_moe_comparison(self):
        data = controls()
        pair = {"optimized": data["release"], "moe": data["grouped"]}
        self.assertIn("moe", compare(pair)["8192"])
        for field, value in (("profile", "other"), ("options", ["-ub", "4096"])):
            changed = deepcopy(pair)
            changed["moe"][field] = value
            with self.assertRaises(ValueError):
                compare(changed)
        pair["moe"]["panels"][0]["samples"][-1]["tokens_sha256"] = "changed"
        with self.assertRaises(ValueError):
            compare(pair)
        with self.assertRaises(ValueError):
            compare({"release": data["release"], "moe": data["grouped"]})

    def test_fusion_pair(self):
        data = controls()
        pair = {"projection": data["release"], "fusion": data["grouped"]}
        self.assertIn("fusion", compare(pair)["8192"])
        for field in ("tokens_sha256", "output_sha256"):
            changed = deepcopy(pair)
            changed["fusion"]["panels"][0]["samples"][1][field] = "changed"
            with self.assertRaises(ValueError):
                compare(changed)
        with self.assertRaises(ValueError):
            compare({"moe": data["release"], "fusion": data["grouped"]})

    def test_fusion_dispatch_and_side_outputs(self):
        probes = check_prefill
        rows = [f"{name} 32 0.5 {'a' * 64}" for name in probes.FUSION_CASES]
        rows += [f"{name} 32 {'b' * 64}" for name in probes.SIDE_OUTPUTS]
        counts = [f"ggml_metal_free: - {k}: {n}" for k, n in probes.DISPATCHES.items()]
        out, err = "\n".join(rows), "\n".join(counts)
        control, _ = probes.parse_fusions(out, "", False)
        fused, dispatches = probes.parse_fusions(out, err, True)
        self.assertEqual(dispatches, probes.DISPATCHES)
        self.assertEqual(control, fused)
        for missing in probes.SIDE_OUTPUTS:
            with self.assertRaises(ValueError):
                probes.parse_fusions(
                    "\n".join(r for r in rows if r.split()[0] != missing), err, True
                )
        for line in counts:
            with self.assertRaises(ValueError):
                probes.parse_fusions(out, err.replace(line, ""), True)
        with self.assertRaises(ValueError):
            probes.parse_fusions(out, err, False)
        original = probes.parse_results(
            "\n".join(f"{k} 32 1 {'a' * 64}" for k in probes.CASES)
        )
        fused["fusion_conv_cache"]["tensor_sha256"] = "c" * 64
        with self.assertRaises(ValueError):
            probes.compare(original | control, original | fused)

    def test_alternating_fusion_trials(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            verified = {}
            names = check_prefill.FUSION_CASES | check_prefill.SIDE_OUTPUTS
            for mode in ("projection", "fusion"):
                (root / mode).mkdir()
                (root / mode / time_fusion.LIBRARY).write_bytes(mode.encode())
                verified[mode] = dict(
                    backend_sha256=hashlib.sha256(mode.encode()).hexdigest(),
                    operations={
                        "fusion_" + name: dict(output_floats=32, tensor_sha256="a" * 64)
                        for name in names
                    },
                )
            with self.assertRaises(ValueError):
                time_fusion.measure(root, verified, 3)
            rows = [f"{k} 32 0.2 {'a' * 64}" for k in check_prefill.FUSION_CASES]
            rows += [f"{k} 32 {'a' * 64}" for k in check_prefill.SIDE_OUTPUTS]
            run = SimpleNamespace(stdout="\n".join(rows).encode(), stderr=b"")
            with (
                patch.object(time_fusion, "run_probe", return_value=run) as first,
                patch.object(time_fusion.subprocess, "run", return_value=run) as repeat,
            ):
                result = time_fusion.measure(root, verified, 2)
                self.assertEqual(
                    [c.args[1].name for c in first.call_args_list],
                    ["projection", "fusion"],
                )
                self.assertEqual(
                    [c.args[0][0].name for c in repeat.call_args_list],
                    ["fusion", "projection"],
                )
                self.assertEqual(result["fusion"]["median_ms"]["conv"], 0.2)
                verified["fusion"]["operations"]["fusion_partial_cache"][
                    "tensor_sha256"
                ] = "c" * 64
                with self.assertRaises(ValueError):
                    time_fusion.measure(root, verified, 2)
                (root / "projection" / time_fusion.LIBRARY).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "check_prefill"):
                    time_fusion.measure(root, verified, 2)

    def test_joint_quality_and_provenance(self):
        data = controls()
        runs = {"staged": data["release"], "joint": data["grouped"]}
        self.assertIn("joint", compare(runs)["8192"])
        for key in ("tokens_sha256", "output_sha256"):
            changed = deepcopy(runs)
            changed["joint"]["panels"][0]["warmup"][key] = "different"
            with self.assertRaisesRegex(ValueError, "Greedy output changed"):
                compare(changed)
        with self.assertRaises(ValueError):
            joint.scan("    const int base = cnt;")
        with self.assertRaises(ValueError):
            joint.projection("    // Two adjacent Q5_K groups")
        with self.assertRaises(ValueError):
            joint.patch_sources({}, "locality")

    def test_locality_control_and_quality(self):
        data = controls()
        runs = {"staged": data["release"], "locality": data["grouped"]}
        self.assertIn("locality", compare(runs)["8192"])
        with self.assertRaises(ValueError):
            compare({"packed": runs["staged"], "locality": runs["locality"]})
        for key in ("tokens_sha256", "output_sha256"):
            changed = deepcopy(runs)
            changed["locality"]["panels"][0]["samples"][-1][key] = "changed"
            with self.assertRaisesRegex(ValueError, "Greedy output changed"):
                compare(changed)

    def test_locality_patch_keeps_host_and_shader_together(self):
        source = {
            locality.HOST: "ne02/nqptg*8, (ne01 + 7)/8",
            locality.VEC: "(tgpig[0]/8)*Q, tgpig[1]*8 + tgpig[0]%8",
            locality.MATMUL: "    // Each lane produces 16 adjacent weights.",
        }
        with patch.object(
            locality.previous, "patch_sources", side_effect=lambda s, _: s.copy()
        ):
            self.assertEqual(locality.patch_sources(source, "staged"), source)
            result = locality.patch_sources(source, "locality")
            self.assertEqual(result[locality.HOST], "ne02/nqptg*16, (ne01 + 15)/16")
            self.assertEqual(
                result[locality.VEC], "(tgpig[0]/16)*Q, tgpig[1]*16 + tgpig[0]%16"
            )
            self.assertIn("M >= 512 && N >= 256 && K%32 == 0", result[locality.MATMUL])
            for key in source:
                with self.assertRaisesRegex(ValueError, "Unexpected source"):
                    locality.patch_sources({**source, key: ""}, "diagnostic")

    def test_locality_blocks_verify_every_round(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            verified = {}
            for mode in ("staged", "locality"):
                (root / mode).mkdir()
                (root / mode / time_fusion.LIBRARY).write_bytes(mode.encode())
                verified[mode] = {
                    "backend_sha256": hashlib.sha256(mode.encode()).hexdigest()
                }
            cases = time_fusion.BLOCK_CASES
            times = dict.fromkeys(cases, 2.0)
            hashes = dict.fromkeys(cases, "match")
            run = SimpleNamespace(stderr=b"")
            with (
                patch.object(time_fusion, "run_probe", return_value=run),
                patch.object(time_fusion.subprocess, "run", return_value=run),
                patch.object(
                    time_fusion, "parse_attention", return_value=(times, hashes)
                ) as parse,
            ):
                results = time_fusion.measure(root, verified, 2, locality="blocks")
                self.assertEqual(results["locality"]["blocks_sha256"], hashes)
                changed = {**hashes, next(iter(cases)): "mismatch"}
                parse.side_effect = [(times, hashes)] * 3 + [(times, changed)]
                with self.assertRaisesRegex(ValueError, "workload or output changed"):
                    time_fusion.measure(root, verified, 2, locality="blocks")

    def test_packed_comparison(self):
        data = controls()
        runs = {"tiles": data["release"], "packed": data["grouped"]}
        self.assertIn("packed", compare(runs)["8192"])
        with self.assertRaises(ValueError):
            compare({"pair": runs["tiles"], "packed": runs["packed"]})
        for key in ("tokens_sha256", "output_sha256"):
            changed = deepcopy(runs)
            changed["packed"]["panels"][0]["samples"][0][key] = "changed"
            with self.assertRaises(ValueError):
                compare(changed)

    def test_packed_dispatches(self):
        shapes = (
            "1024 16384 2051",
            "513 8192 2051",
            "257 2048 1025",
            "2048 12288 2048",
            "512 32768 2048",
            "256 65535 1024",
            "257 16384 4096",
        )
        log = "".join(f"MPATTN {s}\n" * 8 for s in shapes)
        counts = check_sparse.verify_dispatches(log)
        self.assertEqual(sum(row["dispatches"] for row in counts), 56)
        for bad in (log.replace("65535", "65536"), log.split("\n", 1)[1], log + log):
            with self.assertRaises(ValueError):
                check_sparse.verify_dispatches(bad)

    def test_sparse_measurements(self):
        config = "1 1024 1 1 32 1 1 interleaved 0 cap 0.0"
        line = f"probe {config} median_ms 1.5\n".encode()
        raw = bytes(1024)
        rows, hashes = check_sparse.parse_attention(
            SimpleNamespace(stderr=line, stdout=raw), 1
        )
        self.assertEqual(rows, {config: 1.5})
        self.assertEqual(hashes[config], hashlib.sha256(raw).hexdigest())
        for log, data in (
            (line, raw[:-1]),
            (line * 2, raw * 2),
            (line.replace(b"1.5", b"nan"), raw),
        ):
            with self.assertRaises(ValueError):
                check_sparse.parse_attention(
                    SimpleNamespace(stderr=log, stdout=data), 1
                )

    def test_tiles_control_and_outputs(self):
        data = controls()
        runs = {"pair": data["release"], "tiles": data["grouped"]}
        self.assertIn("tiles", compare(runs)["8192"])
        with self.assertRaises(ValueError):
            compare({"matrix": runs["pair"], "tiles": runs["tiles"]})
        for key in ("tokens_sha256", "output_sha256"):
            changed = deepcopy(runs)
            changed["tiles"]["panels"][0]["samples"][-1][key] = "changed"
            with self.assertRaises(ValueError):
                compare(changed)

    def test_tiles_require_pinned_loop(self):
        from textwrap import indent

        from metalport import gguf

        body = Path(gguf.__file__).with_name("dense_pair.metal").read_text()
        snippet = OFFSETS + "\n" + indent(body, "    ")
        changed = dense_tiles(snippet)
        self.assertEqual(changed.count("mm.run("), 1)
        self.assertIn("base + part64*64", changed)
        for invalid in (snippet + snippet, snippet.replace("k/256", "k/128"), changed):
            with self.assertRaises(ValueError):
                dense_tiles(invalid)

    def test_tiles_require_all_cases(self):
        cases = check_prefill.TILE_CASES
        rows = [f"{name} 64 0.25 {'a' * 64}" for name in sorted(cases)]
        self.assertEqual(
            set(check_prefill.parse_results("\n".join(rows), cases)), cases
        )
        with self.assertRaises(ValueError):
            check_prefill.parse_results("\n".join(rows[:-1]), cases)

    def test_expert_pair_comparison(self):
        data = controls()
        pair = {"matrix": data["release"], "pair": data["grouped"]}
        self.assertIn("pair", compare(pair)["8192"])
        with self.assertRaises(ValueError):
            compare({"fusion": pair["matrix"], "pair": pair["pair"]})
        for key in ("tokens_sha256", "output_sha256"):
            changed = deepcopy(pair)
            changed["pair"]["panels"][0]["samples"][0][key] = "changed"
            with self.assertRaises(ValueError):
                compare(changed)

    def test_paired_iq4_levels(self):
        common = (
            "kvalues_iq4nl_f[16] = {" + ", ".join(f"{i}.f" for i in range(-8, 8)) + "};"
        )
        table = iq4_pairs(common)
        self.assertEqual(table.count("char2("), 256)
        self.assertIn("{char2(-8,-8),char2(-7,-8)", table)
        self.assertIn("char2(7,-8),char2(-8,-7)", table)
        self.assertTrue(table.strip().endswith("char2(7,7)};"))
        with self.assertRaises(ValueError):
            iq4_pairs(common.replace("7.f", "128.f"))

    def test_expert_guard_coverage(self):
        rows = [f"{name} 128 0.5 {'c' * 64}" for name in check_prefill.PAIR_CASES]
        rows.append(f"visible_gate 128 {'a' * 64}")
        stdout = "\n".join(rows)
        stderr = f"ggml_metal_free: - {check_prefill.PAIR_LABEL}: 91"
        control, _ = check_prefill.parse_pairs(stdout, "", False)
        candidate, n = check_prefill.parse_pairs(stdout, stderr, True)
        self.assertEqual(n, 91)
        self.assertEqual(control, candidate)
        for wrong in ("", stderr.replace("91", "78"), stderr.replace("91", "104")):
            with self.assertRaises(ValueError):
                check_prefill.parse_pairs(stdout, wrong, True)
        with self.assertRaises(ValueError):
            check_prefill.parse_pairs(stdout, stderr, False)
        with self.assertRaises(ValueError):
            check_prefill.parse_pairs("\n".join(rows[:-1]), stderr, True)

    def test_matrix_pair(self):
        data = controls()
        pair = {"fusion": data["release"], "matrix": data["grouped"]}
        self.assertIn("matrix", compare(pair)["8192"])
        with self.assertRaises(ValueError):
            compare({"projection": pair["fusion"], "matrix": pair["matrix"]})
        for field in ("input_sha256", "tokens_sha256", "output_sha256"):
            candidate = deepcopy(pair)
            panel = candidate["matrix"]["panels"][0]
            row = panel if field == "input_sha256" else panel["samples"][-1]
            row[field] = "changed"
            with self.assertRaises(ValueError):
                compare(candidate)

    def test_matrix_probe_rejects_missing_or_changed_tensors(self):
        cases = check_prefill.MATRIX_CASES
        lines = [f"{key} 128 1.25 {'a' * 64}" for key in sorted(cases)]
        with self.assertRaises(ValueError):
            check_prefill.parse_results("\n".join(lines[:-1]), cases)
        results = check_prefill.parse_results("\n".join(lines), cases)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            verified = {}
            for mode in ("fusion", "matrix"):
                (root / mode).mkdir()
                (root / mode / time_fusion.LIBRARY).write_bytes(mode.encode())
                verified[mode] = dict(
                    backend_sha256=hashlib.sha256(mode.encode()).hexdigest(),
                    operations={"matrix_" + k: dict(v) for k, v in results.items()},
                )
            run = SimpleNamespace(stdout="\n".join(lines).encode(), stderr=b"")
            with (
                patch.object(time_fusion, "run_probe", return_value=run) as first,
                patch.object(time_fusion.subprocess, "run", return_value=run),
            ):
                timings = time_fusion.measure(root, verified, 2, matrix=True)
                self.assertEqual(first.call_args.args[2].name, "prefill_probe.cpp")
                self.assertEqual(first.call_args.args[4], ("matrix",))
                self.assertEqual(timings["matrix"]["median_ms"]["q5_wide"], 1.25)
                verified["fusion"]["operations"]["matrix_q4_ragged"][
                    "tensor_sha256"
                ] = "d" * 64
                with self.assertRaisesRegex(ValueError, "q4_ragged"):
                    time_fusion.measure(root, verified, 2, matrix=True)

    def test_projection_pair(self):
        data = controls()
        pair = {"moe": data["release"], "projection": data["grouped"]}
        self.assertIn("projection", compare(pair)["8192"])
        for bad in ("optimized", "release", "stock"):
            with self.assertRaises(ValueError):
                compare({bad: pair["moe"], "projection": pair["projection"]})
        pair["projection"]["panels"][0]["warmup"]["output_sha256"] = "different"
        with self.assertRaises(ValueError):
            compare(pair)

    def test_projection_digest(self):
        cases = (
            check_prefill.CASES
            | check_prefill.ROUTE_CASES
            | check_prefill.PROJECTION_CASES
        )
        lines = [f"{case} 400 0.125 {'a' * 64}" for case in sorted(cases)]
        reference = check_prefill.parse_results("\n".join(lines), cases)
        for shape in check_prefill.PROJECTION_CASES:
            candidate = deepcopy(reference)
            candidate[shape]["tensor_sha256"] = "b" * 64
            with self.assertRaises(ValueError):
                check_prefill.compare(reference, candidate)
        with self.assertRaises(ValueError):
            check_prefill.parse_results("\n".join(lines), cases - {"q5_edge"})

    def test_extended_probe(self):
        cases = check_prefill.CASES | check_prefill.ROUTE_CASES
        lines = [f"{case} 100 1.0 {'a' * 64}" for case in sorted(cases)]
        results = check_prefill.parse_results("\n".join(lines), cases)
        check_prefill.compare(results, results)
        for key in check_prefill.ROUTE_CASES:
            changed = deepcopy(results)
            changed[key]["tensor_sha256"] = "b" * 64
            with self.assertRaises(ValueError):
                check_prefill.compare(results, changed)
            del changed[key]
            with self.assertRaises(ValueError):
                check_prefill.compare(results, changed)
        with self.assertRaises(ValueError):
            check_prefill.parse_results("\n".join(lines[1:]), cases)

    def test_operation_probes(self):
        lines = [f"{case} 400 0.125 {'a' * 64}" for case in sorted(check_prefill.CASES)]
        expected = check_prefill.parse_results("\n".join(lines))
        for bad in [
            lines[:-1],
            lines + lines[:1],
            [lines[0].replace("0.125", "nan"), *lines[1:]],
        ]:
            with self.assertRaises(ValueError):
                check_prefill.parse_results("\n".join(bad))
        for field, new in [("tensor_sha256", "b" * 64), ("output_floats", 401)]:
            changed = deepcopy(expected)
            changed["delta"][field] = new
            with self.assertRaises(ValueError):
                check_prefill.compare(expected, changed)

    def test_source_budget(self):
        def request(route, params):
            if route == "apply-template":
                return {"prompt": "startCODE_EXCERPT_HEREend"}
            if not params["parse_special"]:
                self.assertEqual(params["content"], "123456")
            return {"tokens": list(params["content"])}

        self.assertEqual(source_prompt(request, "123456", 11), list("start123end"))
        for n in (8, 15):
            with self.assertRaises(ValueError):
                source_prompt(request, "123456", n)
        data = controls()
        del data["stock"]
        self.assertIn("8192", compare(data))
        data["grouped"]["source_sha256"] = "changed"
        with self.assertRaises(ValueError):
            compare(data)

    def test_pair_dispatches(self):
        noise = "MPGPU 4 MUL_MAT_ID 1.250000\nMPPAIR 2048 invalid\n"
        self.assertEqual(pair_dispatches(noise), [])
        self.assertEqual(
            pair_dispatches("MPPAIR 2048 512\n" * 2 + noise + "MPPAIR 2044 512"),
            [
                {"tokens": 2044, "width": 512, "dispatches": 1},
                {"tokens": 2048, "width": 512, "dispatches": 2},
            ],
        )

    def test_profile(self):
        record = "MPGPU 4 FLASH_ATTN_EXT 1.125000\n"
        with self.assertRaises(ValueError):
            profile_times(record)
        log = record + "".join(
            f"MPGPU {n} FLASH_ATTN_EXT 2.000000\n" for n in (4, 8, 12, 16)
        )
        self.assertEqual(profile_times(log)["4"]["FLASH_ATTN_EXT"], 3.125)

    def test_build_requires_pinned_layout(self):
        self.assertEqual(patch_sources({}, "stock"), {})
        with self.assertRaises(ValueError):
            patch_sources({}, "unknown")
        with self.assertRaises(ValueError):
            patch_sources({"ggml-metal-ops.cpp": "unsupported"}, "grouped")
