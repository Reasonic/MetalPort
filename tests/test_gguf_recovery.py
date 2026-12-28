"""The local server after a worker stopped, with silent clients and with errors. Stand-in worker, no GPU and no model."""

import json
import socket
import threading
import time
import urllib.error
import urllib.request

import pytest

from metalport import Engine
from metalport.gguf import backend, modes, service
from test_gguf_modes import build, gguf

# Answers normally, but stops when a message says so: at once, or after the first piece of a stream.
SCRIPT = """#!/bin/sh
echo '{"protocol":2,"vocab":8}'
while read line; do
  case "$line" in *die*) echo 'the reason' >&2; exit 3;; *later*) echo '{"bytes":[120]}'; echo 'the reason' >&2; exit 3;; esac
  case "$line" in *'"stream"'*) echo '{"bytes":[120]}';; esac
  echo '{"text":"x","tokens":[1],"input_ids":[1],"finish_reason":"stop","stats":{"cache_n":0}}'
done
"""


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "check_binary", lambda *a, **k: None)
    monkeypatch.setattr("test_gguf_modes.SCRIPT", SCRIPT)
    root = modes.install(build(tmp_path / "a", "exact"), build(tmp_path / "b", "fast"), tmp_path / "backend")
    with Engine(gguf(tmp_path / "model.gguf"), backend=root, context=32) as engine:
        yield engine


@pytest.fixture
def port(engine):
    server = service.make_server(engine, 0)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    yield server.server_port
    server.shutdown()
    thread.join()
    server.server_close()


def chat(port, text="hi", stream=False):
    body = dict(messages=[dict(role="user", content=text)], max_tokens=4, stream=stream)
    q = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(q, timeout=20) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def test_the_next_request_works_after_a_crash(port, capfd):
    assert chat(port)[0] == 200
    code, text = chat(port, "die")
    assert code == 500 and "the reason" not in text         # the log can hold local paths
    assert "the reason" in capfd.readouterr().err
    assert chat(port)[0] == 200
    assert "started again" in capfd.readouterr().err


def test_a_worker_that_died_between_requests(port, engine):
    assert chat(port)[0] == 200
    engine._proc.kill()
    engine._proc.wait()
    assert chat(port)[0] == 200


def test_without_reopening_a_dead_worker_is_an_error_and_not_a_lost_client(engine):
    engine._proc.kill()
    engine._proc.wait()
    with pytest.raises(RuntimeError, match="exited early"):
        engine.generate("hi", max_tokens=4)
    assert engine.reopen() and not engine.reopen()
    assert engine.generate("hi", max_tokens=4) == "x"


def test_a_stream_that_breaks_ends_with_an_error(port):
    code, text = chat(port, "later", stream=True)
    assert code == 200 and '"error"' in text and "[DONE]" not in text
    assert chat(port, stream=True)[1].endswith("data: [DONE]\n\n")


def test_an_engine_that_cannot_start_again(port, engine, capfd):
    chat(port, "die")
    engine.model.rename(engine.model.with_suffix(".away"))
    (engine._settings["backend"] / "packed/metalport-engine").write_text("changed")
    assert chat(port)[0] == 503
    assert "rebuild the worker" in capfd.readouterr().err


def test_a_silent_client_does_not_block_the_others(port, monkeypatch):
    monkeypatch.setattr(service.ChatHandler, "timeout", 0.5)
    with socket.create_connection(("127.0.0.1", port)), socket.create_connection(("127.0.0.1", port)) as half:
        half.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: 50\r\n\r\n{")
        start = time.monotonic()
        assert chat(port)[0] == 200
        assert time.monotonic() - start < 10


def test_reopening_keeps_the_mode_and_the_consent(engine):
    engine.set_mode("fast", allow_untested=True)
    engine._proc.kill()
    engine._proc.wait()
    assert engine.reopen() and engine.mode == "fast"


def test_the_server_starts_without_a_name_search(engine, monkeypatch):
    """The search is slow on Macs without a working name service."""
    monkeypatch.setattr("socket.getfqdn", lambda *a: pytest.fail("Searched for the name of this computer"))
    with service.make_server(engine, 0) as server:
        assert (server.server_name, server.server_port) == server.server_address
