"""CPU-only coverage for the MetalPort loop's supervisor and recovery path."""

from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock

from validation.gguf import improvement_loop as loop, improvement_trial as trial


def stamp(day, hour):
    return datetime(2026, 12, day, hour, tzinfo=loop.ZONE).timestamp()


def item(mode="x", seconds=1):
    return dict(
        id=mode,
        area="dense",
        candidate=mode,
        control="control",
        hypothesis="share reads",
        seconds=seconds,
        confidence=0.4,
        effort=14,
    )


class LoopTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.home = Path(stack.enter_context(TemporaryDirectory()))
        for key in ("HOME", "GUARD"):
            stack.enter_context(patch.object(loop, key, self.home))
        self.state = loop.initialize("2026-12-23")
        loop.enqueue(self.state, item())

    def test_no_cutoff(self):
        self.state["continuous_since"] = stamp(23, 5)
        for day in (23, 26, 31):
            for hour in (0, 6, 12, 21, 22):
                self.assertEqual(
                    loop.schedule(self.state, stamp(day, hour))["mode"], "continuous"
                )
        self.assertEqual(
            loop.schedule(self.state, stamp(31, 15))["due"], ["morning-2026-12-31"]
        )

    def test_migration_and_progress(self):
        self.state.pop("continuous_since")
        self.state["activity"] = [3600, 3599, 0]
        loop.enable_continuous(self.state, stamp(23, 8))
        self.assertEqual(self.state["active_seconds"], 7199)
        self.assertEqual(loop.schedule(self.state, stamp(24, 1))["due"], [])
        self.state["active_seconds"] += 1
        self.assertEqual(loop.schedule(self.state, stamp(24, 1))["due"], ["progress-1"])
        self.state["sent"].append("progress-1")
        self.assertFalse(loop.schedule(self.state, stamp(24, 2))["due"])
        self.assertEqual(
            loop.schedule(self.state, stamp(24, 6))["due"], ["morning-2026-12-24"]
        )
        loop.enable_continuous(self.state, stamp(25, 9))
        self.assertEqual(self.state["active_seconds"], 7200)
        self.assertEqual(self.state["queue"][0]["id"], "x")

    def test_sustained_gpu_and_cpu(self):
        for cpu, gpu in [(0.1, 200000000), (0.50, 0)]:
            monitor = loop.Availability()
            with (
                patch.object(loop, "render_check", return_value=None),
                patch.object(loop.time, "monotonic", side_effect=range(3)),
                patch.object(
                    loop,
                    "sample_resources",
                    side_effect=[(None, cpu, {9: gpu * i}) for i in range(3)],
                ),
            ):
                self.assertIsNone(monitor.check())
                self.assertIn(
                    "competing CPU or GPU load", [monitor.check(), monitor.check()]
                )

    def test_background_burst(self):
        with (
            patch.object(loop, "render_check", return_value=None),
            patch.object(loop.time, "monotonic", side_effect=[0, 1, 2, 30]),
            patch.object(
                loop,
                "sample_resources",
                side_effect=[
                    (None, 0.1, {7: n}) for n in (0, 800000000, 805000000, 805000000)
                ],
            ),
        ):
            monitor = loop.Availability()
            for _ in range(3):
                self.assertIsNone(monitor.check())
            self.assertEqual(monitor.check(), "sampling interrupted")

    def test_excludes_own_worker_only(self):
        rows = "101 77 800 metalport-engine test\n" + "102 1 1 desktop test\n" * 60
        clients = [
            dict(
                IORegistryEntryID=k,
                IOUserClientCreator=f"pid {k}, job",
                AppUsage=[dict(accumulatedGPUTime=123)],
            )
            for k in (101, 102)
        ]
        with (
            patch.object(
                loop.subprocess,
                "check_output",
                side_effect=[rows, loop.plistlib.dumps(clients), rows],
            ),
            patch.object(loop.os, "cpu_count", return_value=10),
        ):
            self.assertEqual(loop.sample_resources(77), (None, 0.06, {102: 123}))
            self.assertEqual(loop.sample_resources()[0], "other GPU job active")

    def test_blocks_missing_counters(self):
        with (
            patch.object(loop, "render_check", return_value=None),
            patch.object(loop, "sample_resources", side_effect=ValueError),
        ):
            self.assertEqual(
                loop.Availability().check(), "resource visibility unavailable"
            )

    def test_priority_and_repeats(self):
        loop.enqueue(self.state, item("fast", 2))
        self.assertEqual(self.state["queue"][0]["id"], "fast")
        for candidate in (item(), item("../bad"), item("zero", 0), item("control")):
            with self.assertRaises(ValueError):
                loop.enqueue(self.state, candidate)
        self.state["prior"] = {"old vs control": {}}
        with self.assertRaises(ValueError):
            loop.enqueue(self.state, item("old"))

    def test_reprofile_after_three_misses(self):
        for name in ("m1", "m2", "m3"):
            loop.enqueue(self.state, item(name))
        for _ in range(3):
            loop.review(self.state, dict(decision="reject", reason="threshold"))
        self.assertEqual(self.state["queue"][0]["area"], "profile")
        self.assertEqual(len(self.state["shelved"]), 1)
        loop.review(self.state, dict(decision="profiled", reason="new trace"))
        with self.assertRaises(ValueError):
            loop.enqueue(self.state, item("dense4"))
        loop.enqueue(self.state, dict(item("next"), area="attention"))
        loop.review(self.state, dict(decision="reject", reason="threshold"))
        self.assertNotIn("shelved_area", self.state)

    def test_valid_job_advances_once(self):
        folder = self.home / "runs/x"
        loop.save(folder / "result.json", dict(decision="reject", reason="threshold"))
        child = Mock(returncode=0)
        child.poll.return_value = 0
        with (
            patch.object(loop.time, "time", return_value=stamp(23, 22)),
            patch.object(loop, "IDLE", 0),
            patch.object(loop.Availability, "check", return_value=None),
            patch.object(loop, "pressure", return_value=None),
            patch.object(loop.subprocess, "Popen", return_value=child) as spawn,
        ):
            self.assertEqual(loop.run(self.state), "x reject")
            self.assertEqual(loop.run(self.state), "needs PM assignment")
            spawn.assert_called_once()
        self.assertEqual(len(self.state["history"]), 1)
        self.assertTrue((self.home / "report.md").exists())

    def test_exclusion(self):
        with loop.exclusive(self.home / "guard.lock"), self.assertRaises(SystemExit):
            with loop.exclusive(self.home / "guard.lock"):
                self.fail("overlap")

    def test_holds(self):
        with (
            patch.object(loop.subprocess, "Popen") as spawn,
            patch.object(loop, "render_check", return_value="busy"),
        ):
            with patch.object(loop.time, "time", return_value=stamp(23, 14)):
                self.assertEqual(loop.run(self.state), "busy")
            with patch.object(loop.time, "time", return_value=stamp(23, 22)):
                self.assertEqual(loop.run(self.state), "busy")
                (self.home / "PAUSE").touch()
                self.assertEqual(loop.run(self.state), "manual pause")
            spawn.assert_not_called()

    def test_render_interrupt_keeps_task(self):
        child = Mock(pid=1234)
        child.poll.return_value = None
        with (
            patch.object(loop.time, "time", return_value=stamp(23, 22)),
            patch.object(loop, "IDLE", 0),
            patch.object(loop.Availability, "check", side_effect=[None, None, "busy"]),
            patch.object(loop, "pressure", return_value=None),
            patch.object(loop.subprocess, "Popen", return_value=child),
            patch.object(loop.os, "killpg") as stop,
        ):
            self.assertEqual(loop.run(self.state), "busy")
            stop.assert_called_once_with(1234, loop.signal.SIGTERM)
        self.assertEqual(len(self.state["queue"]), 1)
        self.assertFalse(self.state["history"])
        self.assertEqual(self.state["active_seconds"], 0)

    def test_fail_closed(self):
        with patch(
            "importlib.util.spec_from_file_location", side_effect=PermissionError
        ):
            self.assertIsNotNone(loop.render_check())

    def test_discovery_checkpoint_is_separate(self):
        gold = loop.load(loop.ROOT / "evidence/qwen4/verification-logits.json")
        job = dict(item(), discovery=True)

        def measure(model, path, fixture, gold, **kw):
            wall = 98 if path.name == "round5-x" else 100
            return {"stats": {"prompt_n": int(fixture.name[6:]) * 1024, "wall_ms": wall}}

        def assess(pairs):
            return {"decision": "reject" if len(pairs) == 10 else "incomplete"}

        with (
            patch.object(trial, "manifest", return_value={}),
            patch.object(trial.compare_verifiers, "libraries"),
            patch.object(trial.backend, "model_hashes", return_value=gold["model_sha256"]),
            patch.object(trial.engine_fixture, "measure", side_effect=measure) as run,
            patch.object(trial, "check_pair"),
            patch.object(trial, "assess", side_effect=assess),
        ):
            verdict = trial.run(self.home, job)
            self.assertEqual(verdict["decision"], "reject")
            self.assertEqual(run.call_count, 24)
            trial.run(self.home, job)
            self.assertEqual(run.call_count, 24)
            self.assertEqual(len(loop.load(self.home / "screen.json")), 2)
            self.assertEqual(len(loop.load(self.home / "pairs.json")), 10)
            with patch.object(trial, "decide", return_value="defer"):
                self.assertEqual(trial.run(self.home, job)["decision"], "deferred")
                self.assertEqual(run.call_count, 24)

    def test_trial_skips_complete_pairs(self):
        folder = self.home
        cached = [
            dict(
                round=i,
                **{
                    s: dict(manifest={}, stats={"prompt_n": n * 1024})
                    for s in ("direct", "candidate")
                },
            )
            for i in range(4)
            for n in (16, 32)
        ]
        loop.save(folder / "pairs.json", cached)

        def fake(model, path, fixture, gold, **kw):
            return {"stats": {"prompt_n": int(fixture.name[6:]) * 1024}}

        gold = loop.load(loop.ROOT / "evidence/qwen4/verification-logits.json")
        with (
            patch.object(trial, "manifest", return_value={}),
            patch.object(trial.compare_verifiers, "libraries"),
            patch.object(
                trial.backend, "model_hashes", return_value=gold["model_sha256"]
            ),
            patch.object(trial.engine_fixture, "measure", side_effect=fake) as measure,
            patch.object(trial, "check_pair"),
            patch.object(trial, "assess", return_value={"decision": "reject"}),
        ):
            trial.run(folder, item())
            trial.run(folder, item())
        self.assertEqual(measure.call_count, 4)
        rows = loop.load(folder / "pairs.json")
        self.assertEqual(len(rows), 10)
        self.assertEqual(rows[-1]["order"], ["candidate", "direct"])
