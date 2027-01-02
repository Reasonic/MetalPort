"""Loopback chat endpoint for a local Engine."""

import ipaddress
import json
import selectors
import socket
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from uuid import uuid4

from .engine import CHOICE, NO_ROOM, REASONING, Silent, Stop, _messages, _positive, no_room, token_choice


# Settings that many programs send with every request, with the values that change nothing here.
NEUTRAL = dict(
    presence_penalty=(0,),
    frequency_penalty=(0,),
    logprobs=(False,),
    top_logprobs=(0,),
    stop=("", []),
    tools=([],),
    functions=([],),
    tool_choice=("none", "auto"),
    parallel_tool_calls=(False, True),
    logit_bias=({},),
    response_format=({"type": "text"},),
    store=(False,),
)


KNOWN = {
    "model",
    "messages",
    "max_tokens",
    "max_completion_tokens",
    "stream",
    "stream_options",
    "cache_salt",
    "temperature",
    "n",
}


def plain(body):
    """The request without what changes nothing: null, neutral values, and the name of whoever asks. Texts in parts are put together."""
    if not isinstance(body, dict):
        return body
    if isinstance(body.get("messages"), list):
        body = dict(body, messages=[whole(m) for m in body["messages"]])
    return {
        k: v
        for k, v in body.items()
        if v is not None and k != "user" and v not in NEUTRAL.get(k, ())
    }


def whole(message):
    """A message with its content as one text. Programs may send a list of parts instead: [{"type": "text", "text": "..."}]."""
    if not isinstance(message, dict):
        return message
    message = {k: v for k, v in message.items() if v is not None or k == "content"}
    parts = message.get("content")
    if isinstance(parts, list):
        for p in parts:
            kind = p.get("type") if isinstance(p, dict) else None
            if kind != "text" or not isinstance(p.get("text"), str):
                raise ValueError(
                    "A message takes only text"
                    + (f", not {kind}" if isinstance(kind, str) and kind != "text" else "")
                )
        message["content"] = "".join(p["text"] for p in parts)
    return message


def stop_texts(body):
    """One to four texts that end an answer."""
    stop = body.get("stop", [])
    stop = [stop] if isinstance(stop, str) else stop
    if not isinstance(stop, list) or len(stop) > 4 or not all(isinstance(s, str) for s in stop):
        raise ValueError("stop is a text or a list of up to four")
    return [s for s in stop if s]


def fields(body, context, samples=False):
    """samples: whether the engine can choose tokens with a temperature and end at stop texts."""
    if samples and isinstance(body, dict):
        token_choice({k: body.get(k) for k in CHOICE})
        stop_texts(body)
        if body.get("tools") or body.get("functions"):
            raise ValueError("Tools are not supported")
        if body.get("presence_penalty") or body.get("frequency_penalty"):
            raise ValueError("presence_penalty and frequency_penalty can only be 0")
        body = {k: v for k, v in body.items() if k not in (*CHOICE, "stop")}
    unknown = set(body) - KNOWN if isinstance(body, dict) else {"this"}
    if unknown or not isinstance(body.get("messages"), list):
        if samples:
            raise ValueError("Not supported: " + ", ".join(sorted(unknown)) if unknown else "messages is a list")
        raise ValueError(
            "Only text chat, greedy selection and one completion are supported"
        )
    if (
        body.get("model", "metalport") != "metalport"
        or type(body.get("temperature", 0)) not in (float, int)
        or body.get("temperature", 0) != 0
        or type(body.get("n", 1)) is not int
        or body.get("n", 1) != 1
    ):
        raise ValueError(
            "Use model metalport" + (" and n=1" if samples else ", temperature 0 and n=1")
        )
    if "max_tokens" in body and "max_completion_tokens" in body:
        raise ValueError("Specify one output limit")
    count = body.get("max_tokens", body.get("max_completion_tokens", 512))
    if not _positive(count, context - 1) or type(body.get("stream", False)) is not bool:
        raise ValueError("Invalid token limit or streaming option")
    options = body.get("stream_options")
    if options is not None and (
        not body.get("stream")
        or not isinstance(options, dict)
        or set(options) != {"include_usage"}
        or type(options["include_usage"]) is not bool
    ):
        raise ValueError("stream_options takes include_usage, for streams only")
    if not isinstance(body.get("cache_salt", ""), str):
        raise ValueError("cache_salt is a text")
    return _messages(body.get("messages")), count, body.get("stream", False)


def usage(result):
    n, m = len(result["input_ids"]), len(result["tokens"])
    return dict(
        prompt_tokens=n,
        completion_tokens=m,
        total_tokens=n + m,
        prompt_tokens_details=dict(cached_tokens=result["stats"]["cache_n"]),
    )


def log_line(stats):
    """One answer in numbers for the server's log, never its text. Empty for the worker on llama.cpp, which doesn't time its rounds."""
    if "rounds_ms" not in stats:
        return ""
    made, rounds = stats["predicted_n"], stats["rounds"]
    rows = sum(int(k) * n for k, n in stats["widths"].items())
    right = max(0, stats["accepted_n"] - stats["markup_n"])  # without the silent beginning, which is checked with the prompt
    each = max(rounds, 1)
    return (
        f"answer: prompt={stats['prompt_n']} kept={stats['cache_n']} first_ms={stats['first_ms']:.0f} tokens={made} rounds={rounds} "
        f"rows_a_round={rows / each:.2f} ms_a_round={stats['rounds_ms'] / each:.2f} "
        f"from_draft={right / max(made, 1):.1%} guesses_right={right / max(rows - rounds, 1):.1%} "
        f"shared_rounds={stats['shared_rounds']} write_ms={stats['decode_ms']:.0f} "
        f"above_limit_mb={stats['above_bytes'] / 1e6:.0f}\n"
    )


class UntilGone(Stop):
    """Stops an answer when its client hangs up, also while the prompt is read and nothing is sent yet. close() ends the watch."""

    def __init__(self, client):
        super().__init__()
        self._client = client
        self._end, self._ended = socket.socketpair()
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()

    def _watch(self):
        with selectors.DefaultSelector() as events:
            for s in (self._client, self._ended):
                events.register(s, selectors.EVENT_READ)
            if any(key.fileobj is self._ended for key, _ in events.select()):
                return
        try:
            gone = not self._client.recv(1, socket.MSG_PEEK)
        except OSError:
            gone = True
        if gone:        # otherwise it sent something behind its request, and hanging up cannot be seen behind that
            self.set()

    def close(self):
        self._end.close()
        self._thread.join()
        self._ended.close()


class ChatHandler(BaseHTTPRequestHandler):
    # Where one request runs at a time, a client that connects and stays silent blocks the others.
    timeout = 30

    def log_message(self, *args):
        pass

    def reply(self, code, payload):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def failed(self, exc, code, message, started=False):
        """The reason goes to the terminal of the server, not to the client. Only that the memory is taken is told there too: the user can do something about it."""
        if no_room(exc):
            code, message = 503, NO_ROOM
        print(message + ": " + str(exc), file=sys.stderr, flush=True)
        error = dict(error=dict(message=message, type="server_error"))
        try:
            if started:  # the status line is gone, so the stream ends with an error and no [DONE]
                self.wfile.write(("data: " + json.dumps(error) + "\n\n").encode())
            else:
                self.reply(code, error)
        except OSError:
            pass

    def do_GET(self):
        if self.path == "/v1/models":
            self.reply(
                200,
                dict(
                    object="list",
                    data=[
                        dict(
                            id="metalport", object="model", owned_by="local", created=0
                        )
                    ],
                ),
            )
        elif self.path == "/v1/engine":
            engine = self.server.engine
            self.reply(200, dict(object="engine", engine=engine.engine_name, mode=engine.mode, reason=engine.engine_reason, left_out=engine.left_out,
                                 switched_off=list(engine.switched_off), hangs=engine.hangs, message=engine.messages.last if engine.messages else None))
        else:
            self.send_error(404)

    def do_DELETE(self):
        """DELETE /v1/chats: forget the chats and prompts kept in memory. Only for programs on this computer, never for a web page:
        browsers name the page's origin in every DELETE, and no answer here allows another one."""
        if self.path != "/v1/chats":
            self.send_error(404)
        elif "Origin" in self.headers or not ipaddress.ip_address(self.client_address[0]).is_loopback:
            self.send_error(403)
        else:
            try:
                self.server.engine.reset()
                self.reply(200, dict(object="chats", deleted=True))
            except (RuntimeError, OSError) as exc:
                self.failed(exc, 503, "The engine stopped")

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        if "Origin" in self.headers or "Transfer-Encoding" in self.headers:
            self.send_error(403)
            return
        engine, reasoning = self.server.engine, self.server.reasoning
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if (
                not 0 < size <= 8 * 1024 * 1024
                or self.headers.get_content_type() != "application/json"
            ):
                raise ValueError("Expected JSON up to 8 MiB")
            body = plain(json.loads(self.rfile.read(size)))
            messages, count, stream = fields(body, engine.context, getattr(engine, "samples", False))
            ends = stop_texts(body)
            choice = {k: body[k] for k in CHOICE if k in body} if getattr(engine, "samples", False) else None
            counted = (body.get("stream_options") or {}).get("include_usage", False)
            salt = body.get("cache_salt")
        except (ValueError, TypeError) as exc:
            self.reply(
                400, dict(error=dict(message=str(exc), type="invalid_request_error"))
            )
            return
        try:
            before = engine.engine_name
            if engine.reopen():
                why = f". MetalPort's own engine does not: {engine.engine_reason}" if engine.engine_reason else ""
                again = " and was started again" if engine.engine_name == before else ""
                print(f"The engine had stopped{again}. Now {engine.engine_name} answers{why}", file=sys.stderr, flush=True)
        except (RuntimeError, ValueError, OSError) as exc:
            self.failed(exc, 503, "The engine stopped and could not start again")
            return
        info = dict(
            id="chatcmpl-" + uuid4().hex, created=int(time.time()), model="metalport"
        )
        started, result = False, {}
        stop = UntilGone(self.connection)
        try:
            if stream:
                pieces = engine.stream(messages, max_tokens=count, reasoning=reasoning, cache_salt=salt, choice=choice, stop_texts=ends, stop=stop, result=result)
                first = next(pieces, None)

                def event(choices, **more):
                    data = dict(
                        **info, object="chat.completion.chunk", choices=choices, **more
                    )
                    self.wfile.write(("data: " + json.dumps(data) + "\n\n").encode())

                def send(delta, finish=None):
                    event([dict(index=0, delta=delta, finish_reason=finish)])

                try:
                    started = True
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    send(dict(role="assistant"))
                    if first is not None:
                        send(dict([first]))
                    for piece in pieces:
                        send(dict([piece]))
                    send({}, result["finish_reason"])
                    if counted:
                        event([], usage=usage(result))
                    self.wfile.write(b"data: [DONE]\n\n")
                finally:
                    # The next answer begins behind the end of this one. If the client has gone, it ends now.
                    stop.set()
                    for _ in pieces:
                        pass
            else:
                text = engine.generate(messages, max_tokens=count, reasoning=reasoning, cache_salt=salt, choice=choice, stop_texts=ends, stop=stop, result=result)
                message = result.get("message", dict(content=text))
                self.reply(
                    200,
                    dict(
                        **info,
                        object="chat.completion",
                        choices=[
                            dict(
                                index=0,
                                message=dict(
                                    role="assistant",
                                    **{
                                        k: v
                                        for k, v in message.items()
                                        if v or k == "content"
                                    },
                                ),
                                finish_reason=result["finish_reason"],
                            )
                        ],
                        usage=usage(result),
                    ),
                )
        except (BrokenPipeError, ConnectionResetError):
            return
        except ValueError as exc:
            if not started:
                self.reply(400, dict(error=dict(message=str(exc))))
        except RuntimeError as exc:
            self.failed(exc, 500, "The engine stopped answering and was ended. Ask again" if isinstance(exc, Silent) else "Local generation failed", started)
        finally:
            stop.close()
            engine.last_result = None
            sys.stderr.write(log_line(result.get("stats", {})))
            sys.stderr.flush()


# The address the server listens on.
HOST = "127.0.0.1"


def only_this_computer():
    """Whether nobody else can reach the server."""
    return ipaddress.ip_address(HOST).is_loopback


class ChatServer(HTTPServer):
    request_queue_size = 64

    def server_bind(self):
        """Without HTTPServer's search for the name of this computer. It can take many seconds and nothing uses it."""
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class ManyServer(socketserver.ThreadingMixIn, ChatServer):
    """A thread for each request, for an engine that answers several at once."""

    daemon_threads = True


def make_server(engine, port, reasoning="auto"):
    """A server for one engine that does not run yet. Port 0 takes a free one.

    reasoning is an Engine.stream option. Parts go to reasoning_content and content.
    """
    if reasoning not in REASONING:
        raise ValueError("Unknown reasoning option")
    if engine.cache_mb:
        raise ValueError("Disable prefix reuse on the shared endpoint")
    if engine.shared_mb and not only_this_computer():
        # Answer times show whether somebody used the same system prompt before.
        raise ValueError("Share prompt beginnings only on a server for this computer")
    if engine.beginning == "auto" and not only_this_computer():
        engine.beginning = "off"
        engine._ask_beginning(None)
    if not only_this_computer():
        if engine.chats_mb:     # for the same reason
            raise ValueError("Keep chats only on a server for this computer")
        engine.chats_mb = 0
    server = (ManyServer if engine.several else ChatServer)((HOST, port), ChatHandler)
    server.engine = engine
    server.reasoning = reasoning
    engine.listen(lambda line: print("MetalPort's own engine: " + line, file=sys.stderr, flush=True))
    return server


def serve_local(engine, port, reasoning="auto"):
    if not _positive(port, 65535):
        raise ValueError("Choose a valid port")
    with make_server(engine, port, reasoning) as server:
        print(
            "Local %sAPI at http://%s:%d/v1, %s mode"
            % ("" if getattr(engine, "samples", False) else "greedy ", HOST, server.server_port, engine.mode),
            flush=True,
        )
        for line in engine.notices:
            print(line, flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
