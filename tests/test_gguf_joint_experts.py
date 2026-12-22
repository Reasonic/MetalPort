"""Independent coverage checks for joint expert schedules and M5 audits."""

from collections import Counter
import json
from pathlib import Path
from random import Random
from unittest import TestCase

from validation.gguf import build_joint_experts, build_joint_prompt, screen_schedules


class Layout(TestCase):
    def test_consumer_addresses_invert_private_store(self):
        # Each lane reads four runs of eight floats. Compare every element
        # against the output offsets of the two-row gate projection.
        for layout in ("lanes", "striped", "sorted"):
            addresses = set()
            for slot in range(32):
                for lane in range(16):
                    ix, it = divmod(lane, 8)
                    iq, ir = divmod(it, 4)
                    base = ix * 256 + iq * 64 + ir * 8
                    for segment, delta in enumerate((0, 32, 128, 160)):
                        for i in range(8):
                            row = base + delta + i
                            if layout == "lanes":
                                read = slot * 512 + lane * 32 + segment * 8 + i
                                write = (
                                    slot * 512
                                    + (row & 256)
                                    + (row & 64) * 2
                                    + (row & 24) * 4
                                    + (row & 128) // 8
                                    + (row & 32) // 4
                                    + (row & 7)
                                )
                            elif layout == "striped":
                                read = (
                                    slot * 32
                                    + (ix * 256 + iq * 64 + delta) * 32
                                    + ir * 8
                                    + i
                                )
                                write = (row // 32 * 32 + slot) * 32 + row % 32
                            else:
                                read = write = slot * 512 + row
                            self.assertEqual(read, write)
                            addresses.add(read)
            self.assertEqual(addresses, set(range(32 * 512)))

    def test_routes_preserve_multiplicity_and_original_slot(self):
        rng = Random(375)
        for ids in (
            [-1] * 32,
            [1] * 32,
            list(range(8)) * 4,
            list(range(32)),
            *([rng.randrange(-1, n) for _ in range(32)] for n in range(1, 65)),
        ):
            order = sorted(range(32), key=ids.__getitem__)
            for width in (2, 4):
                visited = Counter()
                for slot, expert in enumerate(ids):
                    if expert < 0:
                        continue
                    group = [i for i in range(32) if ids[i] == expert]
                    rank = group.index(slot)
                    paired = rank % 2 or rank + 1 < len(group)
                    for sg in range(width):
                        if width == 4 and len(group) == 4:
                            dest, part = group[sg], rank
                        elif paired:
                            dest = group[rank ^ 1] if sg % 2 else slot
                            part = (sg // 2) * 2 + rank % 2
                            physical = order.index(slot)
                            if sg % 2:
                                physical += -1 if rank % 2 else 1
                            self.assertEqual(order[physical], dest)
                        else:
                            dest, part = slot, sg
                        visited[dest, part] += 1
                self.assertEqual(
                    visited,
                    Counter(
                        (i, j)
                        for i, x in enumerate(ids)
                        if x >= 0
                        for j in range(width)
                    ),
                )

    def test_dispatch_and_guards(self):
        for module in (build_joint_experts, build_joint_prompt):
            src = {}
            self.assertIs(module.apply(src, "control"), src)
            with self.assertRaises(ValueError):
                module.apply(src, "unknown")
        with self.assertRaises(ValueError):
            screen_schedules.check_joint("save", "loaded kernel_mp_joint_glu")
        for condition in (
            "mp_expert_check(",
            "down->src[2]!=ids",
            "mp_plan_buffer(nodes)<0",
            "ggml_can_fuse_subgraph_ext(",
            "mp_overlaps(glu, down)",
        ):
            self.assertIn(condition, build_joint_experts.CHECK)


class Comparisons(TestCase):
    def test_isolation_keeps_control_runtime_and_refuses_changed_build(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from validation.gguf.compare_joint import (
            backend,
            isolate,
            LIBRARY,
            LIBS,
            METAL,
            WORKER,
        )

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            control, candidate = root / "current", root / "new"
            for base in (control, candidate):
                lib = base / "packed"
                lib.mkdir(parents=True)
                (lib / "llama-server").write_bytes(b"pinned")
                (lib / METAL).symlink_to(LIBRARY)
                for key in (*LIBS, WORKER):
                    (lib / key).write_text(base.name + key)
                (lib / (WORKER + ".json")).write_text(
                    json.dumps({k: backend.sha(lib / k) for k in (*LIBS, WORKER)})
                )
            with patch.object(
                backend, "SERVER", backend.sha(control / "packed" / "llama-server")
            ):
                staged = root / "staged"
                manifest = isolate(control, candidate, staged)
                self.assertEqual(
                    manifest["control"][WORKER], manifest["candidate"][WORKER]
                )
                self.assertEqual((staged / "packed" / METAL).read_text(), "new" + METAL)
                self.assertEqual(
                    (control / "packed" / METAL).read_text(), "current" + METAL
                )
                (candidate / "packed" / METAL).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "manifest mismatch"):
                    isolate(control, candidate, root / "again")

    def test_work_and_score_checks(self):
        from validation.gguf.compare_joint import check_pair, DIGESTS, WORK
        from copy import deepcopy

        row = {key: "digest" for key in DIGESTS}
        row["stats"] = {key: 0 for key in WORK}
        check_pair(row, deepcopy(row))
        for key in (*DIGESTS, *WORK):
            changed = deepcopy(row)
            (changed if key in DIGESTS else changed["stats"])[key] = 1
            with self.assertRaises(ValueError):
                check_pair(row, changed)
        row["stats"]["cache_n"] = 1
        with self.assertRaises(ValueError):
            check_pair(row, row)

    def test_prompt_dispatch(self):
        screen_schedules.check_joint_prompt("control", "")
        with self.assertRaises(ValueError):
            screen_schedules.check_joint_prompt(
                "compact16", "MP_COMPACT 2048 512 8 2048"
            )
        with self.assertRaises(ValueError):
            screen_schedules.check_joint_prompt("control", "MP_COMPACT 1024 768 4 513")


class Measurements(TestCase):
    def test_audits(self):
        directory = Path(__file__).resolve().parents[1] / "evidence" / "engine"
        report = json.loads((directory / "joint-experts.json").read_text())
        prior = json.loads((directory / "weight-reuse.json").read_text())
        for name, run in report["screens"].items():
            self.assertEqual(run["failures"], {})
            self.assertEqual(len(run["outputs"]), 7 if name == "prompt" else 17)
            self.assertEqual(set(run["samples_ms"]), set(run["metal_sha256"]))
            for samples in run["samples_ms"].values():
                self.assertEqual(len(samples), 4)
        self.assertEqual(
            report["screens"]["route"]["outputs"], report["screens"]["wide"]["outputs"]
        )
        proof = report["trace"]
        self.assertEqual(len({x["scores_sha256"] for x in proof.values()}), 1)
        n = proof["control"]["counts"]["MP_SHORT_GLU 2048 512 8 4"]
        self.assertGreater(n, 0)
        for mode in ("save", "sorted"):
            self.assertEqual(proof[mode]["counts"], {"MP_JOINT 2048 512 2048": n})
        proof = report["prompt_trace"]
        self.assertEqual(
            proof["compact16"]["scores_sha256"],
            report["trace"]["control"]["scores_sha256"],
        )
        self.assertEqual(proof["control"]["counts"], {})
        self.assertEqual(sum(proof["compact16"]["counts"].values()), 52)
        both = report["combined_trace"]
        self.assertEqual(both["scores_sha256"], proof["compact16"]["scores_sha256"])
        self.assertEqual(
            both["counts"],
            {**proof["compact16"]["counts"], **report["trace"]["save"]["counts"]},
        )
        for suite in ("transfer", "combined_transfer"):
            self.assertEqual(set(report[suite]), {"q25", "q35", "smol"})
            for name, fields in report[suite].items():
                self.assertEqual(set(fields), {"code", "multilingual", "structured"})
                for case, record in fields.items():
                    for key in ("input_sha256", "output_sha256", "scores_sha256"):
                        self.assertEqual(
                            record[key], prior["transfer"][name]["diverse"][case][key]
                        )
                    self.assertEqual(record["checks"]["mtp"]["predictor"], "direct")
                    self.assertTrue(record["checks"]["mtp"]["fallback"])
        old = {
            x["stats"]["prompt_n"]: x for x in prior["long"] if x["mode"] == "control"
        }
        from validation.gguf.compare_joint import check_pair, METAL

        rows = report["long"]
        self.assertEqual(len(rows), 12)
        for candidate in ("save", "compact16", "combined"):
            self.assertEqual(
                sorted(x["stats"]["prompt_n"] for x in rows if x["mode"] == candidate),
                [16384, 32768],
            )
        for x, y in zip(rows[::2], rows[1::2]):
            check_pair(x, y)
            self.assertIn("control", (x["mode"], y["mode"]))
            self.assertEqual(
                {k for k in x["manifest"] if x["manifest"][k] != y["manifest"][k]},
                {METAL},
            )
        for row in rows:
            ref = old[row["stats"]["prompt_n"]]
            for key in (
                "input_sha256",
                "output_sha256",
                "tokens_sha256",
                "scores_sha256",
            ):
                self.assertEqual(row[key], ref[key])
            for key in (
                "prompt_ends",
                "cache_n",
                "widths",
                "accepted_n",
                "draft_n",
                "rejections",
            ):
                self.assertEqual(row["stats"][key], ref["stats"][key])
            if row["mode"] == "combined":
                self.assertEqual(
                    row["manifest"][METAL], report["combined_manifest"][METAL]
                )
                continue
            lib = METAL
            screen = "prompt" if row["mode"].startswith("compact") else "route"
            self.assertEqual(
                row["manifest"][lib],
                report["screens"][screen]["metal_sha256"][row["mode"]],
            )
