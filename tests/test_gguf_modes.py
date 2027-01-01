"""Exact and fast mode selection with a stand-in worker. No GPU and no model."""

import argparse
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

from metalport import Engine
from metalport.gguf import backend, cli, modes, service
from metalport.gguf.engine import LIBS, WORKER

SCRIPT = """#!/bin/sh
echo '{"protocol":2,"vocab":8,"architecture":"NAME"}'
while read line; do echo '{"text":"NAME","tokens":[1],"input_ids":[1],"stats":{}}'; done
"""


def text(s):
    return struct.pack("<Q", len(s)) + s


def gguf(path, arch=b"qwen4exp", version=3, kind=None):
    """A header whose architecture comes after every kind of value."""
    pairs = [
        text(b"a.flag") + struct.pack("<IB", 7, 1),
        text(b"a.size") + struct.pack("<IQ", 10, 5),
        text(b"a.name") + struct.pack("<I", 8) + text(b"x" * 9),
        text(b"a.words") + struct.pack("<IIQ", 9, 8, 2) + text(b"one") + text(b"three"),
        text(b"a.nums") + struct.pack("<IIQ", 9, 4, 3) + bytes(12),
    ]
    if arch:
        pairs.append(text(b"general.architecture") + struct.pack("<I", 8) + text(arch))
    if kind is not None:
        pairs.append(text(b"general.file_type") + struct.pack("<II", 4, kind))
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", version, 0, len(pairs)) + b"".join(pairs))
    return path


def build(path, name):
    """A worker folder in the layout of the real builders."""
    root = path / "packed"
    root.mkdir(parents=True)
    for lib in LIBS:
        (root / lib).write_text(name + lib + " MP_VERIFY_WIDTH")
    (root / WORKER).write_text(SCRIPT.replace("NAME", name))
    (root / WORKER).chmod(0o755)
    hashes = {n: backend.sha(root / n) for n in (*LIBS, WORKER)}
    (root / (WORKER + ".json")).write_text(json.dumps(hashes))
    return path


class ModeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        keep = patch.object(backend, "check_binary")
        keep.start()
        self.addCleanup(keep.stop)
        self.dir = Path(tmp.name)
        self.exact = build(self.dir / "a", "exact")
        self.fast = build(self.dir / "b", "fast")
        self.root = modes.install(self.exact, self.fast, self.dir / "backend")
        self.model = gguf(self.dir / "model.gguf")

    def engine(self, **options):
        return Engine(self.model, backend=self.root, context=32, **options)

    def test_exact_is_the_default(self):
        with self.engine() as engine:
            self.assertEqual((engine.mode, engine.generate("x", max_tokens=1)), ("exact", "exact"))
            self.assertEqual(engine.capabilities["mode"], "exact")

    def test_fast_must_be_requested(self):
        with self.engine(mode="fast") as engine:
            self.assertEqual((engine.mode, engine.generate("x", max_tokens=1)), ("fast", "fast"))
            with self.assertRaisesRegex(ValueError, "exact mode"):
                engine.calibrate([[1]], max_tokens=1)

    def test_switch_and_back(self):
        with self.engine() as engine:
            first = engine._proc
            engine.set_mode("exact")
            self.assertIs(engine._proc, first)
            engine._routes = {"code": 1}
            for mode in ("fast", "exact"):
                engine.set_mode(mode)
                self.assertEqual(engine.generate("x", max_tokens=1), mode)
                self.assertEqual(engine.capabilities["mode"], mode)
            self.assertEqual(engine.routes, {})
            self.assertIsNotNone(first.returncode)

    def test_failed_switch_keeps_the_running_worker(self):
        with self.engine() as engine:
            (self.root / "fast/libllama.1.dylib").write_text("changed")
            for mode in ("fast", "other"):
                with self.assertRaises(ValueError):
                    engine.set_mode(mode)
            self.assertEqual(engine.generate("x", max_tokens=1), "exact")

    def test_switch_refuses_busy_and_closed_engines(self):
        engine = self.engine()
        engine._lock.acquire()
        with self.assertRaisesRegex(RuntimeError, "busy"):
            engine.set_mode("fast")
        engine._lock.release()
        engine.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            engine.set_mode("fast")

    def test_only_the_documented_switches_reach_the_worker(self):
        with patch.dict("os.environ", {"MP_M2_UNIT": "1", "MP_DRAFT_TREE": "0", "MP_DRAFT_ROWS": "9", "LLAMA_X": "1"}), self.engine() as engine:
            env = engine._prepare("exact")[1]
            self.assertEqual(engine.notices, ["Test switches are set: MP_M2_UNIT=1, MP_DRAFT_TREE=0"])
        self.assertEqual((env["MP_M2_UNIT"], env["MP_DRAFT_TREE"]), ("1", "0"))
        self.assertFalse({"MP_DRAFT_ROWS", "LLAMA_X"} & set(env))
        with self.engine() as engine:
            self.assertEqual(engine.notices, [])

    def test_chats_are_kept_by_default_only_for_models_that_passed_the_tests(self):
        """Fast mode with Qwen4, and with Muse Glimmer on an M4 Max. Others keep them when the user names a limit, a folder or reading ahead. Exact mode never does."""
        for chip, arch, own in (
            ("M4 Max", "qwen4exp", -1), ("M5", "qwen4exp", -1), ("M2", "qwen4exp", -1), ("M4 Max", "muse-glimmer", -1), ("M5", "muse-glimmer", 0),
            ("M4", "muse-glimmer", 0), ("M5 Max", "muse-glimmer", 0), ("", "muse-glimmer", 0), ("M4 Max", "llama", 0),
        ):
            with patch("metalport.gguf.modes.architecture", return_value=arch), patch("metalport.gguf.engine._chip", return_value=["Apple", *chip.split()]), self.engine() as engine:
                for mode, settings, want in (
                    ("fast", dict(chats_mb=None), own), ("fast", dict(chats_mb=0), 0), ("fast", dict(chats_mb=300), 300),
                    ("fast", dict(chats_mb=None, read_ahead=32), -1), ("fast", dict(chats_mb=None, chats_dir=Path("x")), -1),
                    ("exact", dict(chats_mb=300), 0),
                ):
                    engine.mode, engine.read_ahead, engine.chats_dir = mode, 0, None
                    for name, value in settings.items():
                        setattr(engine, name, value)
                    self.assertEqual(engine._chats_limit(), want, (chip, arch, mode, settings))

    def test_everyone_names_the_same_limit_for_kept_chats(self):
        """The worker sets it, the option, the class and the page for users describe it."""
        root = Path(backend.__file__).resolve().parents[2]
        for name, want in (
            ("metalport/gguf/engine.cpp", "CHATS_BOUND = size_t(768) << 20;"), ("metalport/gguf/engine.py", "most 768 MiB. When macOS runs short"),
            ("metalport/gguf/cli.py", "has left, at most 768 MiB, and 0 for other models"), ("docs/NATIVE_ENGINE.md", "has left after the model, at most 768 MiB."),
        ):
            self.assertIn(want, (root / name).read_text(encoding="utf-8"), name)

    def test_no_worker_keeps_graphs_unless_asked(self):
        """Both modes, every chip. A user's own MP_M2_NO stays and GRAPHS joins it."""
        for chip in ("M1", "M2", "M4 Max", "M5"):
            for mode in ("exact", "fast"):
                for user, want in (({}, {"GRAPHS"}), ({"MP_M2_NO": "ROWS,STEP"}, {"ROWS", "STEP", "GRAPHS"}), ({"MP_GRAPHS": "1", "MP_M2_NO": "ROWS"}, {"ROWS"})):
                    with patch.dict("os.environ", user), patch("metalport.gguf.engine._chip", return_value=["Apple", *chip.split()]), self.engine() as engine:
                        self.assertEqual(set(engine._prepare(mode)[1]["MP_M2_NO"].split(",")) - {"STREAMGATE", "EXPERTS", "NET2"}, want)

    def test_defaults_for_a_separate_draft(self):
        """Depth and prompt batch follow the mode and the chip. A setting by the user wins."""
        with self.engine() as engine:
            self.assertNotIn("depth", engine._request("x", 4, "lookup"))
            self.assertEqual((engine.depth, engine.drafting_off), (3, None))
            engine.plugin = "dflash2"
            for m2, mode, batch, want in (
                (True, "fast", 0, "512"), (True, "exact", 0, None), (False, "fast", 0, None), (True, "fast", 64, "64"), (False, "exact", 64, "64"),
            ):
                engine._settings["batch"] = batch
                with patch("metalport.gguf.engine._chip_is_m2", return_value=m2):
                    _, env, _ = engine._prepare(mode)
                self.assertEqual(env.get("MP_ENGINE_BATCH"), want)
                self.assertEqual(env["MP_ENGINE_ROUTES"], "rows")
            for mode, depth in (("fast", 15), ("exact", 7)):
                engine.set_mode(mode)
                self.assertEqual(engine.depth, depth)
        with self.engine(depth=2) as engine:
            self.assertEqual((engine.depth, engine._request("x", 4, "lookup")["depth"]), (2, 2))

    def test_the_server_shares_beginnings_only_on_request(self):
        """Equal scores with sharing are shown for few models and chips."""
        parser = argparse.ArgumentParser()
        cli.arguments(parser)
        base = f"serve --backend {self.root} --model {self.model}"
        for extra, want in (("", 0), (" --shared-mb 8", 8)):
            with patch("metalport.gguf.service.serve_local") as server:
                cli.serve(parser.parse_args((base + extra).split()))
            engine = server.call_args.args[0]
            self.assertEqual((engine.shared_mb, engine._request("x", 4, None)["shared_mb"]), (want, want))

    def test_only_a_server_for_this_computer_shares_beginnings(self):
        """Answer times could show others which system prompts were used before."""
        self.assertTrue(service.only_this_computer())
        with service.make_server(self.engine(shared_mb=8), 0) as server:
            self.assertEqual(server.server_address[0], "127.0.0.1")
        with patch.object(service, "HOST", "192.0.2.1"), patch.object(service, "ChatServer") as http:
            with self.assertRaisesRegex(ValueError, "this computer"):
                service.make_server(self.engine(shared_mb=8), 0)
            http.assert_not_called()

    def test_exact_mode_reads_the_beginning_ahead_only_where_scores_stay_equal(self):
        for chip, arch, kind, want in (("M5", b"muse-glimmer", 14, True), ("M4 Max", b"muse-glimmer", 14, True), ("M4", b"muse-glimmer", 14, False), ("M5", b"muse-glimmer", 15, False), ("M2", b"muse-glimmer", 14, False), ("M5", b"qwen4exp", 30, False), ("", b"other", 1, False)):
            gguf(self.model, arch, kind=kind)
            self.assertEqual(modes.keeps_scores_when_split(self.model, chip), want)

    def test_untested_model_needs_consent(self):
        gguf(self.model, b"other")
        with self.assertRaisesRegex(ValueError, "no quality test for other"):
            self.engine(mode="fast")
        with self.engine(mode="fast", allow_untested=True) as engine:
            self.assertEqual(engine.mode, "fast")
        with self.engine() as engine:
            self.assertEqual(engine.mode, "exact")

    def test_auto_is_fast_only_where_it_was_tested(self):
        for chip, arch, kind, want in (
            ("M4 Max", b"qwen4exp", 30, "fast"), ("M4 Max", b"muse-glimmer", 14, "fast"), ("M5", b"muse-glimmer", 14, "fast"), ("M5 Max", b"qwen4exp", 30, "fast"),
            ("M5 Max", b"muse-glimmer", 14, "exact"), ("M5 Pro", b"qwen4exp", 30, "exact"), ("M4", b"qwen4exp", 30, "exact"), ("M2", b"qwen4exp", 30, "exact"), ("", b"qwen4exp", 30, "exact"),
            ("M5", b"qwen4exp", 14, "exact"), ("M5", b"qwen4exp", None, "exact"), ("M5", b"other", 30, "exact"),
        ):
            gguf(self.model, arch, kind=kind)
            with patch("metalport.gguf.engine._chip", return_value=["Apple", *chip.split()]), self.engine(mode="auto") as engine:
                self.assertEqual((engine.mode, engine.generate("x", max_tokens=1)), (want, want), (chip, arch, kind))
                self.assertTrue(engine.notices[0].startswith(want.capitalize() + " mode"))
                engine.set_mode("exact")
                self.assertEqual(engine.notices, [])

    def test_auto_without_a_fast_library_and_with_a_changed_one(self):
        gguf(self.model, kind=30)
        with patch("metalport.gguf.engine._chip", return_value=["Apple", "M5"]):
            with self.assertRaisesRegex(ValueError, "fast mode only"):
                self.engine(mode="auto", allow_untested=True)
            (self.root / "fast/libggml-metal.1.dylib").write_text("changed")
            with self.assertRaisesRegex(ValueError, "label"):
                self.engine(mode="auto")
            (self.root / "fast").rename(self.root / "away")
            with self.engine(mode="auto") as engine:
                self.assertEqual(engine.mode, "exact")

    def test_modes_are_never_mixed_up(self):
        for options in (
            dict(mode="fast", variant="staged"),
            dict(mode="quick"),
            dict(allow_untested=True),
            dict(mode="fast", allow_untested=1),
        ):
            with self.assertRaises(ValueError):
                self.engine(**options)
        # The fast library in the place of the exact one.
        (self.root / "packed").rename(self.root / "old")
        (self.root / "fast").rename(self.root / "packed")
        with self.assertRaisesRegex(ValueError, "not exact"):
            self.engine()
        with self.assertRaisesRegex(ValueError, "no fast mode"):
            self.engine(mode="fast")

    def test_changed_library_breaks_the_label(self):
        (self.root / "fast/libggml-metal.1.dylib").write_text("changed")
        with self.assertRaisesRegex(ValueError, "label"):
            self.engine(mode="fast")

    def test_install_checks(self):
        with self.assertRaisesRegex(ValueError, "same Metal"):
            modes.install(self.exact, self.exact, self.dir / "c")
        with self.assertRaisesRegex(ValueError, "new output"):
            modes.install(self.exact, self.fast, self.root)
        with self.assertRaisesRegex(ValueError, "labelled fast"):
            modes.install(self.root / "fast", self.exact, self.dir / "c")
        (self.fast / "packed" / LIBS[0]).write_text("changed")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            modes.install(self.exact, self.fast, self.dir / "c")
        self.assertFalse((self.dir / "c").exists())

    def test_architecture(self):
        self.assertEqual(modes.architecture(self.model), "qwen4exp")
        with self.assertRaisesRegex(ValueError, "no architecture"):
            modes.architecture(gguf(self.dir / "n", None))
        whole = self.model.read_bytes()
        for data in (b"", b"GGML" + whole[4:], whole[:-3], whole[:40]):
            self.model.write_bytes(data)
            with self.assertRaises(ValueError):
                modes.architecture(self.model)

    def test_command_line(self):
        parser = argparse.ArgumentParser()
        cli.arguments(parser)
        base = f"run --backend {self.root} --model {self.model} --prompt hey --tokens 1"
        self.assertEqual(parser.parse_args(base.split()).mode, "exact")
        with patch("builtins.print") as out:
            cli.run(parser.parse_args((base + " --engine native --mode fast").split()))
        out.assert_called_with("fast")
        gguf(self.model, kind=30)
        with patch("metalport.gguf.engine._chip", return_value=["Apple", "M5"]), patch("builtins.print") as out:
            cli.run(parser.parse_args((base + " --engine native --mode auto").split()))
            out.assert_called_with("fast")
            with patch.object(backend, "_complete", return_value=([1], [1], "exact")):      # a check against stock takes exact mode
                cli.run(parser.parse_args((base + " --engine native --mode auto --verify").split()))
            out.assert_called_with("exact")
        for extra in (" --mode fast", " --engine native --mode fast --verify", " --allow-untested"):
            with self.assertRaises(ValueError):
                cli.run(parser.parse_args((base + extra).split()))
        self.assertEqual(
            parser.parse_args(f"serve --backend b --model m --mode fast".split()).mode, "fast"
        )


if __name__ == "__main__":
    unittest.main()


@pytest.mark.parametrize("action", ["run", "serve"])
@pytest.mark.parametrize("extra", [[], ["--mode", "exact"], ["--mode", "fast"], ["--mode", "auto"]])
def test_the_real_command_line_reaches_the_gguf_command(monkeypatch, action, extra):
    """--mode once overwrote the variable that names the command, so run and serve crashed at start."""
    from metalport import __main__ as entry
    from metalport.gguf import cli

    seen = []
    monkeypatch.setattr(cli, "main", seen.append)
    words = ["metalport", "gguf", action, "--backend", "b", "--model", "m", *extra]
    monkeypatch.setattr("sys.argv", words + (["--prompt", "hi"] if action == "run" else []))
    entry.main()
    assert [(a.action, a.mode) for a in seen] == [(action, extra[1] if extra else "exact")]
