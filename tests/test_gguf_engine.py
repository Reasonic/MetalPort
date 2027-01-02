"""Exercise the engine protocol, selection policy and timing gate without a GPU."""

import argparse
import io
import json
import socket
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from metalport import Engine
from metalport.gguf import cli
from metalport.gguf.engine import _messages, token_choice
from metalport.gguf.engine_benchmark import compare, qualify, qualify_depths, summarize
from metalport.gguf.service import fields, plain, serve_local


def fake(*events):
    worker = Engine.__new__(Engine)
    worker._proc = Mock()
    worker._proc.poll.return_value = None
    worker._proc.stdout = io.BytesIO(
        b"".join(json.dumps(e).encode() + b"\n" for e in events)
    )
    worker._proc.stdin = io.BytesIO()
    worker._log = io.BytesIO()
    worker._lock = threading.Lock()
    worker._routes = {}
    worker._route_depths = {}
    worker.capabilities = {"vocab": 8}
    worker.context = 32
    worker.plugin = "none"
    worker.can_verify = True
    worker.gpu_select = False
    worker.cache_mb = 0
    worker.shared_mb = 0
    worker.beginning = "off"
    worker.chats_mb = 0
    worker.read_ahead = 0
    worker.chats_dir = None
    worker.predictor = "direct"
    worker.depth = 3
    worker._depth = None
    return worker


class WorkerTests(unittest.TestCase):
    def test_text_stream_handles_partial_characters(self):
        with fake({"bytes": [226]}, {"bytes": [130, 172]}, {"text": "€"}) as engine:
            stream = engine.stream("a", max_tokens=2)
            self.assertEqual(next(stream), "€")
            with self.assertRaisesRegex(RuntimeError, "busy"):
                engine.generate("b", max_tokens=1)
            self.assertEqual(list(stream), [])
            self.assertEqual(engine.last_result["text"], "€")

    def test_cancellation_closes_unread_pipe(self):
        with fake({"bytes": [97]}, {"text": "abc"}) as engine:
            pieces = engine.stream("x", max_tokens=2)
            next(pieces)
            pieces.close()
            self.assertIsNone(engine._proc)
            with self.assertRaisesRegex(RuntimeError, "closed"):
                engine.generate("x", max_tokens=1)

    def test_recover_validation_error(self):
        with fake({"invalid": "too long"}, {"text": "ok"}, {"reset": True}) as engine:
            with self.assertRaisesRegex(ValueError, "too long"):
                engine.generate("long text", max_tokens=5)
            self.assertEqual(engine.generate("x", max_tokens=2), "ok")
            engine.reset()
            self.assertIsNone(engine.last_result)

    def test_fatal_error_and_eof_close(self):
        for events in ([], [{"error": "invalid backend"}]):
            with fake(*events) as engine:
                with self.assertRaises(RuntimeError):
                    engine.generate("x", max_tokens=1)
                self.assertIsNone(engine._proc)

    def test_metal_memory_failure_is_diagnosed_and_closes_worker(self):
        with fake({"error": "graph execution failed"}) as engine:
            engine._log.write(
                b"unrelated private path "
                + b"x" * 8500
                + b"Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)"
            )
            with self.assertRaisesRegex(RuntimeError, "out of unified memory") as error:
                engine.generate("x", max_tokens=1)
            self.assertNotIn("private", str(error.exception))
            self.assertIsNone(engine._proc)
            self.assertIsNone(engine.last_result)
        for left, message in ((60, "^graph execution failed$"), (8, "probably for lack of memory: only 8% is free")):
            with fake({"error": "graph execution failed"}) as engine, patch("metalport.gguf.engine._memory_left", return_value=left):
                engine._log.write(b"unrelated graph error")
                with self.assertRaisesRegex(RuntimeError, message):
                    engine.generate("x", max_tokens=1)

    def test_a_draft_model_that_does_not_fit_is_refused(self):
        for used, hybrid, fits in ((22.9, True, False), (21.0, True, True), (22.9, False, True)):
            ready = {"protocol": 2, "hybrid": hybrid, "gpu_memory": {"used": used, "most": 22.9}}
            with fake() as engine, patch("metalport.gguf.engine.subprocess.Popen") as start:
                engine.model, engine.plugin, engine.context = "m", "dflash2", 16384
                start.return_value.stdout = io.BytesIO(json.dumps(ready).encode() + b"\n")
                start.return_value.poll.return_value = None
                if fits:
                    engine._start("fast", (Path("."), {}, True))
                else:
                    with self.assertRaisesRegex(RuntimeError, "smaller context, or the model's own predictor"):
                        engine._start("fast", (Path("."), {}, True))
                    self.assertIsNone(engine._proc)

    def test_conservative_defaults(self):
        with fake({"text": "answer"}, {"text": "answer"}) as engine:
            engine.generate("hello", max_tokens=2)
            engine.generate_ids([0, 1], max_tokens=2, predictor="auto")
            first, second = map(json.loads, engine._proc.stdin.getvalue().splitlines())
            self.assertEqual(first["predictor"], "direct")
            self.assertEqual(second["routes"], {})
            self.assertNotIn("reference", second)
            self.assertEqual(first["cache_mb"], 0)
            with self.assertRaises(ValueError):
                engine.generate_ids([0], max_tokens=2, predictor="mtp")

    def test_regular_build_falls_back_without_verifier(self):
        with fake({"text": "answer"}) as engine:
            engine.can_verify = False
            engine._routes["a"] = "lookup"
            engine.generate("x", max_tokens=4, predictor="auto")
            self.assertEqual(json.loads(engine._proc.stdin.getvalue())["routes"], {})
            with self.assertRaises(ValueError):
                engine.generate("x", max_tokens=4, predictor="lookup")

    def test_calibration_is_per_worker_and_reset(self):
        with fake({"reset": True}) as x, fake() as y:
            x._routes["a"] = "lookup"
            self.assertFalse(y.routes)
            x.routes.clear()
            self.assertTrue(x.routes)
            x.reset()
            self.assertFalse(x.routes)

    def test_reject_invalid_tokens_and_audits(self):
        with fake() as engine:
            for ids in ([], [-1], [8], [True], [0] * 32, "prompt"):
                with self.assertRaises(ValueError):
                    engine.generate_ids(ids, max_tokens=1)
            engine.gpu_select = True
            with self.assertRaises(ValueError):
                engine.generate_ids([1], max_tokens=1, audit=True)
            with self.assertRaises(ValueError):
                engine.calibrate([[1]], max_tokens=1)
            engine.cache_mb = 1
            with self.assertRaises(ValueError):
                engine.calibrate([[1]], max_tokens=1)
            with self.assertRaises(ValueError):
                serve_local(engine, 0)

    def test_explicit_speculation_can_use_private_snapshots(self):
        with fake() as engine:
            engine.cache_mb = 256
            engine.plugin = "qwen4-mtp"
            for mode in ("lookup", "adaptive", "mtp"):
                req = engine._request([1], 4, mode, ids=True, audit=True)
                self.assertEqual(req["cache_mb"], 256)
                self.assertEqual(req["predictor"], mode)
            engine._routes["shared"] = "lookup"
            self.assertFalse(engine._request([1], 4, "auto", ids=True)["routes"])
            with self.assertRaises(ValueError):
                engine.calibrate([[1]], max_tokens=4)
            with self.assertRaises(ValueError):
                compare(engine, [1], 4, "lookup", 1)

    def test_multiple_depths_require_worker_support(self):
        with fake({"reset": True}) as engine:
            with self.assertRaisesRegex(ValueError, "Rebuild"):
                engine.calibrate([], max_tokens=4, depths=(1, 3))
            engine.capabilities.update(route_depths=True, max_depth=3)
            for depths in [(), (1, 1), (0,), (True,), (4,)]:
                with self.assertRaises(ValueError):
                    engine.calibrate([], max_tokens=4, depths=depths)
            for depth in (0, True, 4):
                with self.assertRaises(ValueError):
                    engine.generate_ids([1], max_tokens=4, depth=depth)
            with self.assertRaises(ValueError):
                engine.generate_ids([1], max_tokens=4, predictor="auto", depth=2)
            engine._routes["s"] = "lookup"
            engine._route_depths["s"] = 2
            engine.route_depths.clear()
            self.assertEqual(
                engine._request([1], 4, "auto", ids=True)["route_depths"], {"s": 2}
            )
            engine.cache_mb = 1
            self.assertNotIn("route_depths", engine._request([1], 4, "auto", ids=True))
            engine.reset()
            self.assertFalse(engine.route_depths)

    def test_options_require_explicit_plugin(self):
        for config in (
            dict(predictor="mtp"),
            dict(replay=True),
            dict(retain_first=True, plugin="qwen4-mtp"),
            dict(retain_first=1, replay=True, plugin="qwen4-mtp"),
            dict(draft_rows=65536),
            dict(plugin="arbitrary"),
            dict(cache_mb=1025),
            dict(shared_mb=1025),
            dict(shared_mb=True),
            dict(context=True),
            dict(depth=8),
            dict(variant="../other"),
        ):
            with self.assertRaisesRegex(ValueError, "settings"):
                Engine("missing", backend="missing", **config)

    def test_api_rejects_ignored_fields(self):
        args = dict(messages=_messages("hello"), max_tokens=5)
        self.assertEqual(fields(args, 10), (args["messages"], 5, False))
        for change in (
            dict(stream=1),
            dict(n=2),
            dict(temperature=0.1),
            dict(max_completion_tokens=1),
            dict(messages=[dict(role="developer", content="x")]),
            dict(model="unloaded"),
            dict(seed=4),
            dict(max_tokens=True),
            dict(messages=[]),
            dict(messages="invalid"),
        ):
            with self.assertRaises(ValueError):
                fields({**args, **change}, 10)

    def test_an_engine_that_samples_takes_the_usual_settings(self):
        args = dict(messages=_messages("hello"), max_tokens=5)
        for more in ({}, dict(temperature=0.7), dict(temperature=None, seed=None), dict(temperature=2, top_p=1, top_k=0, seed=2**64 - 1)):
            self.assertEqual(fields({**args, **more}, 10, True), (args["messages"], 5, False))
        for more in (dict(temperature=-1), dict(temperature=float("nan")), dict(temperature=True), dict(top_p=0), dict(top_k=1.5), dict(seed=-1), dict(seed=2**64), dict(n=2), dict(stop=5), dict(stop=["x"]*5), dict(mirostat=1), dict(presence_penalty=1)):
            with self.assertRaisesRegex(ValueError, next(iter(more))):
                fields({**args, **more}, 10, True)
        for more in (dict(stop="x"), dict(stop=["x", "y"])):
            self.assertEqual(fields({**args, **more}, 10, True), (args["messages"], 5, False))
            with self.assertRaises(ValueError):
                fields({**args, **more}, 10)
        self.assertEqual(plain(dict(args, n=None, stop="", tools=[], tool_choice="auto", logprobs=False, presence_penalty=0.0, user="x")), args)
        self.assertEqual(plain(dict(stop="a", logprobs=True, presence_penalty=1)), dict(stop="a", logprobs=True, presence_penalty=1))
        self.assertEqual(token_choice(dict(temperature=0, seed=4)), {})
        self.assertEqual(token_choice(dict(temperature=1, seed=4, top_k=None)), dict(temperature=1, seed=4))
        self.assertNotEqual(token_choice(dict(temperature=1)), token_choice(dict(temperature=1)))

    def test_texts_in_parts_are_one_text(self):
        text = lambda *parts: dict(messages=[dict(role="user", content=[dict(type="text", text=p) for p in parts])])
        self.assertEqual(plain(text("a ", "\n", "b")), dict(messages=[dict(role="user", content="a \nb")]))
        self.assertEqual(plain(dict(messages=[dict(role="assistant", content="a", tool_calls=None, refusal=None)])), dict(messages=[dict(role="assistant", content="a")]))
        for part, word in ((dict(type="image_url", image_url=dict(url="x")), "image_url"), (dict(type="input_audio"), "input_audio"), (dict(type="text"), "only text"), ("a", "only text"), (dict(type="text", text=None), "only text")):
            with self.assertRaisesRegex(ValueError, word):
                plain(dict(messages=[dict(role="user", content=[dict(type="text", text="a"), part])]))
        for messages in ([dict(role="user", content=[])], [dict(role="user", content=None)], ["a"]):       # nothing to answer
            with self.assertRaises(ValueError):
                fields(plain(dict(messages=messages, max_tokens=5)), 10)

    def test_cli_requires_native_opt_in(self):
        parser = argparse.ArgumentParser()
        cli.arguments(parser)
        args = parser.parse_args(
            "run --backend abc --model model --prompt hey --stats".split()
        )
        self.assertEqual(args.engine, "server")
        with self.assertRaises(ValueError):
            cli.run(args)
        args.engine = "native"
        args.verify = args.stream = True
        with self.assertRaises(ValueError):
            cli.run(args)


class NoticeTests(unittest.TestCase):
    def test_a_user_reads_at_start_what_is_off(self):
        with fake() as engine:
            engine.mode, engine.predictor = "exact", "lookup"
            self.assertEqual(engine.notices, [])  # an older worker reports neither
            engine.capabilities.update(notice=None, unproven_drafting="")
            self.assertEqual(engine.notices, [])
            engine.capabilities.update(notice="Told.", unproven_drafting="q2_K")
            self.assertEqual(engine.notices, ["Told.", engine.drafting_off])
            self.assertIn("q2_K", engine.drafting_off)
            self.assertIn("--mode fast", engine.drafting_off)
            parser = argparse.ArgumentParser()
            cli.arguments(parser)
            for action, lines in (("run --prompt hey", 2), ("serve", 0)):
                args = parser.parse_args(
                    (action + " --backend abc --model model").split()
                )
                with (
                    patch("metalport.gguf.engine.Engine", return_value=engine),
                    patch("sys.stderr", io.StringIO()) as err,
                ):
                    cli.native(args)
                self.assertEqual(len(err.getvalue().splitlines()), lines)
            with (
                patch("metalport.gguf.service.make_server") as server,
                patch("sys.stdout", io.StringIO()) as out,
            ):
                server.return_value.__enter__.return_value.server_port = 1
                serve_local(engine, 1)
            self.assertEqual(out.getvalue().splitlines()[1:], engine.notices)
            engine.predictor = "direct"
            self.assertEqual(engine.notices, ["Told."])
            engine.mode, engine.predictor = "fast", "lookup"
            self.assertIsNone(engine.drafting_off)


class BenchmarkTests(unittest.TestCase):
    def test_robust_paired_gate(self):
        def gate(*values):
            return summarize(
                [
                    dict(direct=dict(request_ms=100), candidate=dict(request_ms=x))
                    for x in values
                ]
            )["clears_timing_gate"]

        self.assertTrue(gate(91, 90, 90, 89, 99))
        self.assertFalse(gate(80, 80, 80, 80))
        self.assertFalse(gate(98, 98, 98, 98, 98))
        self.assertFalse(gate(60, 75, 90, 105, 120))

    def test_calibration_requires_independent_consistent_wins(self):
        a = dict(workload="small", input_sha256="a", eligible=True, mode="lookup")
        b = dict(a, input_sha256="b")
        self.assertEqual(qualify([a, b]), {"small": "lookup"})
        for other in (
            a,
            dict(b, eligible=False),
            dict(b, mode="adaptive"),
            dict(b, workload="long"),
        ):
            self.assertEqual(qualify([a, other]), {})
        self.assertFalse(qualify([a, b, dict(b, eligible=False)]))

    def test_depth_choice_requires_the_same_prompts_and_prefers_consistent_savings(
        self,
    ):
        def result(depth, prompt, savings, eligible=True):
            return dict(
                input_sha256=prompt,
                workload="copy",
                mode="lookup",
                depth=depth,
                eligible=eligible,
                summary=dict(median_savings_pct=savings),
            )

        a = result(3, "a", 10)
        b = result(3, "b", 9)
        long = [result(7, "a", 60), result(7, "b", 8)]
        self.assertEqual(
            qualify_depths([a, b, *long]), ({"copy": "lookup"}, {"copy": 3})
        )
        self.assertEqual(
            qualify_depths([a, b, *long, result(3, "a", 12, False)])[1], {"copy": 7}
        )
        self.assertEqual(qualify_depths([a, b, *long, result(1, "c", 11)]), ({}, {}))
        self.assertEqual(
            qualify_depths([a, b, result(1, "a", 9), result(1, "b", 10)])[1],
            {"copy": 1},
        )

    def test_reject_output_and_cache_drift(self):
        for delta in (
            dict(tokens=[2]),
            dict(text="change"),
            dict(input_ids=[0]),
            dict(stats={"cache_n": 1}),
        ):
            base = dict(
                tokens=[1],
                input_ids=[1],
                text="text",
                scores_sha256="abc",
                stats={"prompt_n": 1, "cache_n": 0},
            )
            engine = Mock(cache_mb=0, gpu_select=False)
            engine.generate_ids.side_effect = [base, dict(base, **delta)]
            with self.assertRaises(ValueError):
                compare(engine, [1], 1, "lookup", 5)

    def test_score_drift_and_unmeasured_scores_disqualify(self):
        base = dict(
            tokens=[1],
            input_ids=[1],
            text="text",
            scores_sha256="abc",
            stats={"prompt_n": 1, "cache_n": 0, "draft_n": 1, "workload": "a"},
        )
        for gpu in (True, False):
            engine = Mock(cache_mb=0, gpu_select=gpu)
            engine.generate_ids.side_effect = [
                base,
                dict(base, scores_sha256="abc2"),
            ] + [base] * 10
            r = compare(engine, [1], 1, "lookup", 5)
            self.assertIs(r["scores_equal"], None if gpu else False)
            self.assertFalse(r["eligible"])


class ChatTests(unittest.TestCase):
    @staticmethod
    def handler(engine):
        from email.message import Message
        from metalport.gguf.service import ChatHandler

        handler = ChatHandler.__new__(ChatHandler)
        handler.server = Mock(engine=engine, reasoning="auto")
        handler.path = "/v1/chat/completions"
        body = json.dumps(
            dict(messages=_messages("hello"), max_tokens=4, stream=True)
        ).encode()
        handler.headers = Message()
        handler.headers["Content-Type"] = "application/json"
        handler.headers["Content-Length"] = str(len(body))
        handler.rfile = io.BytesIO(body)
        handler.wfile = io.BytesIO()
        handler.connection, other = socket.socketpair()
        handler.sockets = handler.connection, other
        handler.send_response = Mock()
        handler.send_header = Mock()
        handler.end_headers = Mock()
        return handler

    def test_chat_stream(self):
        with fake({"bytes": [120]}, {"finish_reason": "stop"}) as engine:
            handler = self.handler(engine)
            handler.do_POST()
            output = handler.wfile.getvalue()
            self.assertIn(b'"content": "x"', output)
            self.assertTrue(output.endswith(b"data: [DONE]\n\n"))
            self.assertIsNone(engine.last_result)
            for s in handler.sockets:
                s.close()

    def test_disconnect_drains_events(self):
        with fake(
            {"bytes": [120]},
            {"bytes": [121]},
            {"finish_reason": "stop"},
            {"text": "next"},
        ) as engine:
            handler = self.handler(engine)
            handler.end_headers.side_effect = BrokenPipeError()
            handler.do_POST()
            self.assertEqual(engine.generate("hello", max_tokens=4), "next")
            for s in handler.sockets:
                s.close()
