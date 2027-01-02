"""One long-lived native greedy worker per local Engine instance."""

import codecs
from collections import deque
import json
import os
from pathlib import Path
import queue
import secrets
import subprocess
import tempfile
import threading
import time

from . import backend as gguf, modes, portable
from .messages import Follower, Messages

HEADERS = {
    "include/llama.h": "c959c06ffe64453f92101420bcd152dae5874a7751232b84679bb637322580a0",
    "common/chat.h": "03ed13cee4fe7e69fd6e4a8c878ab9ebc8a4b2e7a4957084d8974a9e29a3d531",
}
PLUGINS = ("none", "qwen4-mtp", "dflash2")
# How chat requests can return a model's reasoning, see Engine.stream.
REASONING = ("auto", "split", "raw")
# Switches of the Metal library for tests on a Mac where a part was not measured yet. The worker gets no other MP_ variable from the caller.
SWITCHES = ("MP_M2_UNIT", "MP_M2_NO", "MP_PAIR_WALK", "MP_HALVES", "MP_DRAFT_TREE", "MP_DRAFT_REPEAT", "MP_FIRST", "MP_FIRST_LEAST", "MP_GREET", "MP_HALF_ROWS", "MP_READ_NE", "MP_GRAPHS", "MP_M2_TRY")
# Whether the engine reads the chat template's own beginning while it has nothing to do, see Engine.
BEGINNINGS = ("auto", "on", "off")
PREDICTORS = ("direct", "auto", "adaptive", "lookup", "mtp", "draft")
# Exact kernels cover checks of up to 8 rows. Wider checks round differently.
EXACT_DEPTH, FAST_DEPTH = 7, 15
# Prompt batch for a separate draft model on M2 chips: as fast as the full batch there, with less memory.
# The fast library's prompt kernels for these chips need 384 rows.
DRAFT_BATCH = 512
LIBS = (
    "libllama.1.dylib",
    "libllama-common.1.dylib",
    "libggml-metal.1.dylib",
    "libggml-base.1.dylib",
    "libggml-cpu.1.dylib",
    "libggml.1.dylib",
)
WORKER = "metalport-engine"


def build_engine(source, backend, *, variant="packed"):
    """Build against trusted local b13044 headers and an isolated variant."""
    src = Path(source).resolve()
    root = Path(backend).resolve()
    if variant not in gguf.VARIANTS:
        raise ValueError("Unknown backend variant")
    for name, digest in HEADERS.items():
        if gguf.sha(src / name) != digest:
            raise ValueError("Expected b13044 headers")
    lib = root / variant
    gguf.check_binary(lib, stock=False)
    hashes = {name: gguf.sha(lib / name) for name in LIBS}
    planes = b"mp_prepare_q8" in (lib / "libggml-metal.1.dylib").read_bytes()
    with tempfile.TemporaryDirectory(dir=lib) as tmp:
        out = Path(tmp) / WORKER
        subprocess.run(
            [
                "clang++",
                "-O3",
                "-std=c++17",
                "-Wno-deprecated-declarations",
                *[
                    f"-I{src / p}"
                    for p in (
                        "include",
                        "common",
                        "vendor",
                        "vendor/sheredom",
                        "ggml/include",
                    )
                ],
                Path(__file__).with_suffix(".cpp"),
                "-L",
                lib,
                "-lllama-common",
                "-lllama",
                "-lggml",
                "-lggml-base",
                "-lggml-cpu",
                *(["-DMP_LOAD_Q8", "-lggml-metal"] if planes else []),
                "-Wl,-rpath,@loader_path",
                "-o",
                out,
            ],
            check=True,
            env=portable.environment(),
        )
        hashes[WORKER] = gguf.sha(out)
        manifest = out.with_suffix(".json")
        manifest.write_text(json.dumps(hashes, sort_keys=True))
        out.replace(lib / WORKER)
        manifest.replace(lib / (WORKER + ".json"))
    return lib / WORKER


def _positive(value, maximum=2**31 - 1):
    return type(value) is int and 0 < value <= maximum


def _messages(prompt):
    if isinstance(prompt, str):
        prompt = [dict(role="user", content=prompt)]
    if (
        not isinstance(prompt, list)
        or not prompt
        or any(
            not isinstance(m, dict)
            or set(m) - {"reasoning_content"} != {"role", "content"}
            or m["role"] not in ("user", "assistant", "system")
            or not isinstance(m["content"], str)
            or not isinstance(m.get("reasoning_content", ""), str)
            or ("reasoning_content" in m and m["role"] != "assistant")
            or not (m["content"].strip() or m.get("reasoning_content", "").strip())
            for m in prompt
        )
    ):
        raise ValueError("Expected a nonempty prompt or text messages")
    return prompt


def _chip():
    return subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
    ).stdout.split()


def _chip_is_m2():
    return _chip()[:2] == ["Apple", "M2"]


def _is_m4_max():
    return _chip()[:3] == ["Apple", "M4", "Max"]


# How Metal and llama.cpp report too little memory in the worker's log.
OUT_OF_MEMORY = (b"kIOGPUCommandBufferCallbackErrorOutOfMemory", b"Insufficient Memory", b"failed to allocate")
# The same in the words of this file and of our own worker's check at the start (Engine::enough in core/engine.mm).
NO_ROOM_WORDS = ("ran out of unified memory", "for lack of memory", "can be freed at the moment")
# For people, also for the client: it names no program and nothing from a log.
NO_ROOM = "There is not enough free memory for this model at the moment. Other programs hold too much of it, perhaps another large model. End that one, then ask again"


class NoRoom(RuntimeError):
    """No engine could answer because the memory is taken."""


def no_room(why):
    """Whether an error, or the reason of a stop, is about memory that is taken."""
    return isinstance(why, NoRoom) or any(x in str(why) for x in (*NO_ROOM_WORDS, *(sign.decode() for sign in OUT_OF_MEMORY)))


def _memory_left():
    """Percent of this Mac's memory that macOS counts as free, 100 if it does not say."""
    try:
        return int(subprocess.run(["/usr/sbin/sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True, check=True).stdout)
    except (OSError, ValueError, subprocess.CalledProcessError):
        return 100


def _is_m5():
    """The M5 itself. Neural Engine and processor are the same in an M5 Max, but its GPU is much faster."""
    return _chip() == ["Apple", "M5"]


def _macos():
    """The main version of macOS. platform.mac_ver() can say 16 for 26, depending on how Python was built."""
    version = subprocess.run(["sysctl", "-n", "kern.osproductversion"], capture_output=True, text=True).stdout
    return int(version.split(".")[0]) if version[:1].isdigit() else 0


def _pieces(root, env):
    """What a backend built with --pieces needs. It is measured on an M4 Max and an M5 only, other chips get nothing.

    The GPU kernels work on every macOS that MetalPort supports. Core ML takes 8-bit inputs
    for the Neural Engine from macOS 26 on. Before that the GPU reads the whole prompt.
    """
    share = root / "share"
    unit = _is_m5()
    if not share.is_dir() or not (unit or _is_m4_max()):
        return {}
    more = {} if unit else {"MP_M2_UNIT": env.get("MP_M2_UNIT", "1")}
    if _macos() >= 26:
        own = share / "m5"          # other shares of the work than on the M4 Max
        more["MP_SHARE"] = str(own if unit and own.is_dir() else share)
        if unit:        # batches of 4,096 tokens need more memory and read no faster there
            more["MP_ENGINE_BATCH"] = env.get("MP_ENGINE_BATCH", "2048")
            more["MP_SHARE_CORES"] = env.get("MP_SHARE_CORES", "0,0")       # its fewer processor cores do not help beside the Neural Engine
            if not own.is_dir():
                more["MP_FIRST"] = env.get("MP_FIRST", "0")
            more["MP_FIRST_LEAST"] = env.get("MP_FIRST_LEAST", "350")       # models for short prompts: 450 tokens gain 24% there, 190 got slower
        elif any(share.glob("read*-*.mlmodelc")):        # Qwen4's prompts too, if asked for, see docs/QWEN4_NEURAL_ENGINE.md
            more["MP_READ_NE"] = env.get("MP_READ_NE", "0")
    return more


def _limits(metal, env):
    """Parts that are off on chips where nobody measured them, or where they did not gain. Their switches in the environment replace this choice.
    The exact library has only one of them, FRONT: a convolution and two norms in one step. An M4 Max reads 0.3 to 0.6% faster with it, but writes 0.4% slower with MTP,
    with equal answers. Writing takes longer than reading there, so it stays off."""
    more = {}
    if b"FRONT" in metal and _is_m4_max():
        more["MP_M2_NO"] = "FRONT"
    if b"STREAMGATE" in metal and not _is_m4_max():
        # For Qwen4's checks of a few rows: the gate in one kernel and experts two rows at a time (both also measured on an M5), and the matrix before the delta net for 2 and 3 rows. HALF: the delta net of long prompts in 16 bits, measured on an M5 only.
        more["MP_M2_NO"] = "NET2" if _is_m5() else "STREAMGATE,EXPERTS,NET2,HALF"
        more["MP_DRAFT_TREE"] = "1"         # trees by the draft's own probabilities: flattened ones showed no gain on an M5
        more["MP_DRAFT_REPEAT"] = "0"       # guesses copied from the prompt
    return {k: v for k, v in more.items() if k not in env}


def _without_graphs(env):
    """Both modes build a graph again when the number of checked rows changes. Keeping one for each number, build_t_qwen4_graphs, saves that time,
    but when one of them needs a larger buffer while drafted steps are queued, the old one goes too early and the request fails. Until that is solved
    GRAPHS joins whatever MP_M2_NO switches off already. MP_GRAPHS=1 keeps the graphs, for trials."""
    off = env.get("MP_M2_NO", "")
    if env.get("MP_GRAPHS") == "1" or "GRAPHS" in off.split(","):
        return {}
    return {"MP_M2_NO": ",".join(x for x in (off, "GRAPHS") if x)}


OWN_START = 120         # seconds that our own engine may take until it is ready. Then llama.cpp's takes over
OWN_SWITCHES = ("MP_MARKUP", "MP_TURN_MS")


class Stop:
    """Ends one answer early, also while its prompt is still read: pass it as stop= and call set() from any thread.

    The answer then ends as usual, with finish_reason "cancelled" in Engine.last_result. Later calls do nothing.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._send = None
        self.asked = False

    def set(self):
        with self._lock:
            if not self.asked and self._send:
                self._send()
            self.asked = True

    def _use(self, send):
        """The engine's way to reach the worker while the request runs there, None afterwards."""
        with self._lock:
            self._send = send
            if self.asked and send:
                send()


CHOICE = ("temperature", "top_p", "top_k", "seed")


def token_choice(asked):
    """How tokens are chosen, checked. None stands for a setting that is not named. Empty if the best token is always taken."""
    given = {k: v for k, v in asked.items() if v is not None}
    for name, number, low, high in (("temperature", (int, float), 0, 2), ("top_p", (int, float), 0, 1), ("top_k", (int,), 0, 2**31 - 1), ("seed", (int,), 0, 2**64 - 1)):
        v = given.get(name, high)
        if isinstance(v, bool) or not isinstance(v, number) or not low <= v <= high or (name == "top_p" and not v):
            raise ValueError(f"{name} is a {'whole number' if float not in number else 'number'} {'above 0 and up' if name == 'top_p' else 'from 0'} to {high}")
    if set(given) - set(CHOICE):
        raise ValueError("Unknown setting: " + ", ".join(sorted(set(given) - set(CHOICE))))
    if not given.get("temperature"):
        return {}
    return dict(given, seed=given.get("seed", secrets.randbits(64)))


def _names(value):
    """A list of names, which the worker sends as such or as one text with commas."""
    return [str(n) for n in (value.split(", ") if isinstance(value, str) and value else value or [])]


# Our own worker shows each ALIVE seconds that it gets on while there are requests: {"alive": tokens it has handled}. Without that or an answer
# for QUIET seconds it is ended, and from NOTED seconds on the log says so. The longest single calculation, 4,096 tokens of a question, takes about
# 8 on an M5 (calculated). Twice within AGAIN seconds, and llama.cpp's goes on.
ALIVE, NOTED, QUIET, AGAIN = 2, 15, 60, 600


class Silent(RuntimeError):
    """The worker gave no sign of life and was ended."""


class _Late:
    """Ends a worker that is not ready in time."""

    def __init__(self, proc, seconds):
        self.why = f"it was not ready after {seconds} seconds"
        self._proc, self._lock, self._over, self._killed = proc, threading.Lock(), False, False
        self._timer = threading.Timer(seconds, self._end)
        self._timer.daemon = True
        self._timer.start()

    def _end(self):
        with self._lock:
            if not self._over:
                self._killed = True
                self._proc.kill()

    def stop(self):
        """Ends the watch. Whether the worker was ended by it."""
        with self._lock:
            self._over = True
        self._timer.cancel()
        return self._killed


class _Lanes:
    """Several requests at once in one worker that can do that, each with a number. One thread reads the worker's lines and hands each to
    the request that it names. Settings and resets have no number, and the worker answers them in their order."""

    def __init__(self, proc, read, tell=None):
        """tell: gets what the watch over the worker's signs of life has to say. Without it there is no watch."""
        self._proc, self._readline, self._tell = proc, read, tell
        self._heard, self._began, self._alive, self._open = 0, 0, None, threading.Event()
        self.silent_at = None       # when the watch ended the worker
        self._lock = threading.Lock()
        self._lanes, self._plain = {}, deque()
        self._number, self._end = 0, None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        if tell:
            threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self):
        """Time counts in steps, so that a Mac that slept or a server that was halted does not look like a silent worker."""
        step, quiet, seen, last = min(1, NOTED/4), 0, None, time.monotonic()
        while self._end is None:
            if not self._lanes and not self._plain:
                self._open.clear()
                if not self._lanes and not self._plain and self._end is None:
                    self._open.wait()
                last = time.monotonic()
            time.sleep(step)
            now, heard = time.monotonic(), (self._heard, self._began)
            quiet, before = (quiet + min(now - last, 2*step) if heard == seen else 0), quiet
            seen, last = heard, now
            if quiet >= QUIET and self._end is None and (self._lanes or self._plain):
                self.silent_at = now
                self._tell(f"no sign of life for {QUIET} seconds with {len(self._lanes) + len(self._plain)} open requests, so it is ended", True)
                self._proc.kill()       # the thread that reads hears that and tells every request
                return
            if quiet >= NOTED > before:
                self._tell(f"no sign of life for {NOTED} seconds", False)

    def _run(self):
        try:
            while True:
                line = self._readline()
                if "alive" in line:
                    if line["alive"] != self._alive:        # a worker that turns in circles is not alive
                        self._alive = line["alive"]
                        self._heard += 1
                    continue
                self._heard += 1
                with self._lock:
                    number = line.get("request")
                    lane = self._lanes.get(number) if number is not None else self._plain.popleft() if self._plain else None
                    if number is not None and "bytes" not in line:
                        self._lanes.pop(number, None)
                if lane:
                    lane.put(line)
        except Exception as exc:        # the worker has ended, and every request hears why
            with self._lock:
                self._end = str(exc) if self.silent_at is None else f"it gave no sign of life for {QUIET} seconds"
                for lane in (*self._lanes.values(), *self._plain):
                    lane.put(None)
            self._open.set()

    def _line(self, lane):
        line = lane.get()
        if line is None:
            raise (RuntimeError if self.silent_at is None else Silent)(self._end)
        return line

    def ask(self, req, numbered=True):
        """Sends a line. Returns what reads the lines of its answer, one a call."""
        lane = queue.SimpleQueue()
        with self._lock:
            if self._end is not None:
                raise RuntimeError(self._end)
            if not self._lanes and not self._plain:
                self._began += 1        # what was before does not count
            if numbered:
                self._number += 1
                req["id"] = self._number
                self._lanes[self._number] = lane
            else:
                self._plain.append(lane)
            self._open.set()
            self._write(req)
        return lambda: self._line(lane)

    def cancel(self, number):
        with self._lock:
            if number in self._lanes:
                self._write(dict(cancel=number))

    def _write(self, line):
        try:
            self._proc.stdin.write(json.dumps(line).encode() + b"\n")
            self._proc.stdin.flush()
        except (OSError, ValueError):
            pass        # the worker has ended, and the thread that reads tells everybody

    @property
    def ended(self):
        return self._end is not None

    @property
    def why(self):
        """What the worker said at its end."""
        return " ".join((self._end or "").split())[-300:].rstrip(".")

    @property
    def running(self):
        with self._lock:
            return len(self._lanes) + len(self._plain)

    def close(self):
        """After the worker has ended."""
        self._thread.join()


class Engine:
    """Local single-sequence inference. Each instance owns one isolated session.

    mode="exact" keeps the reference scores. It drafts only with weight formats that are
    known to keep them, see drafting_off, and else generates directly
    and reports a "fallback" in the stats. mode="fast" uses rounded arithmetic,
    so answers can differ. It is limited to tested models unless allow_untested.
    mode="auto" takes fast where its loss of quality was measured on this chip with
    this model and is small, else exact. The attribute mode says which one runs.

    fast_engine says what answers in fast mode. "metalport" is MetalPort's own engine,
    "llama.cpp" the one that exact mode always uses. "auto" takes our own where it
    is released, see modes.OWN_LINES, and where it has all settings. If it does not start,
    llama.cpp's starts instead. If it stops later, the answers under way end with an
    error and reopen() goes on with llama.cpp's. One answer never comes from both.
    "metalport" has no such way back. engine_name says which one runs and engine_reason
    why it isn't our own.

    plugin="dflash2" with draft_model=PATH and predictor="draft" proposes tokens
    from a separate DFlash2 GGUF. draft_sure is an optional minimum probability.
    depth is the most tokens of one draft. Without it that is 3, and for dflash2
    7 in exact and 15 in fast mode, where the plugin picks a depth up to it.
    draft_costs repeats an earlier run's depth choices, see its "draft" stats.
    batch lowers the prompt batch, and with it memory. 0 keeps the default, which is
    512 for dflash2 in fast mode on an M2, because the draft copies data of every row,
    and 4096 for Muse with the Neural Engine. 2048 is the usual one.

    cache_mb keeps whole prompts for repeats. shared_mb keeps only what comes before
    the first user message, so different chats read the same system prompt once.
    Both are limits in MiB. With shared_mb every chat prompt stops at that point,
    restored or not, so both ways compute the same scores. A model with a sliding
    window cannot restore a longer prefix than that window with the same last bits,
    so only fast mode keeps those.

    beginning is about the text that the model's own chat template puts before the
    first user message, such as Muse's standard system prompt. It is the same for all
    chats. With "on" the worker reads it as soon as it has nothing to do, and again
    when its date changes, so that no question has to. "auto" does that in fast
    mode, and in exact mode where the scores were shown to stay the same. The server's
    default is "auto", this class reads every prompt in full unless told otherwise.

    chats_mb is memory in MiB for chats. With it the next question of a chat reads only
    what is new, also when other chats came between. The oldest chats leave first, and
    no more is used than the graphics chip has left. They stay in the worker's memory,
    never on disk, and reset() forgets them. Only fast mode does this, because the
    batches differ from those of a new chat. 0, the default here, reads every prompt in
    full. None keeps chats only for models where that was tested, see modes.keeps_chats, or
    with chats_dir or read_ahead. It then takes half of what the graphics chip has left, at
    most 768 MiB. When macOS runs short of memory, the saved chats go first.

    chats_dir is a folder for the same chats, so that they outlive the worker and that
    more of them fit: at most chats_disk_mb MiB, the oldest leave first. The text of the
    chats is then on the disk. The files are readable for this user only, but not encrypted,
    and a backup of the folder contains the chats. Files of another model or build are not loaded, but they
    count for the limit. reset() deletes the files of all. read_ahead is for chats that come
    back without the reasoning of the last answer, so that it has to be read again. With a number the
    worker does that right after the answer, so many tokens at a time. Another chat waits for one
    such piece at most. 0, the default, leaves it to the next question. Requests with different cache_salt share no chat.
    """

    mode = "exact"
    _choice = None      # why mode="auto" took this mode
    engine_name = modes.LLAMA
    engine_reason = None        # in fast mode: why MetalPort's own engine does not answer
    messages = None             # what our own engine reports while it runs, see messages.py
    switched_off = ()           # parts that it has switched off since its start, for example after an error
    hangs = 0                   # how often our own engine was ended because it gave no sign of life
    _silent_at = None
    _follower = None
    _fast_engine = modes.LLAMA
    _left = None        # why our own engine was given up while it ran

    _switches = ()
    _lanes = None       # for a worker that answers several requests at once

    def __init__(
        self,
        model,
        *,
        backend,
        variant="packed",
        context=18432,
        predictor="direct",
        depth=None,
        cache_mb=0,
        shared_mb=0,
        beginning="off",
        chats_mb=0,
        read_ahead=0,
        chats_dir=None,
        chats_disk_mb=8192,
        gpu_select=False,
        plugin="none",
        draft_rows=0,
        replay=False,
        retain_first=False,
        draft_model=None,
        draft_sure=0.0,
        draft_costs=None,
        batch=0,
        mode="exact",
        allow_untested=False,
        fast_engine=modes.AUTO,
    ):
        if (
            variant not in gguf.VARIANTS
            or predictor not in PREDICTORS
            or plugin not in PLUGINS
            or (predictor in ("mtp", "draft") and plugin == "none")
            or ((draft_rows or replay) and plugin != "qwen4-mtp")
            or (draft_model is None) != (plugin != "dflash2")
            or not _positive(context)
            or context < 2
            or not (
                depth is None
                or _positive(depth, FAST_DEPTH if plugin == "dflash2" else EXACT_DEPTH)
            )
            or type(draft_sure) not in (int, float)
            or not 0 <= draft_sure <= 1
            or type(batch) is not int
            or (batch and not 32 <= batch <= 4096)
            or type(cache_mb) is not int
            or not 0 <= cache_mb <= 1024
            or type(shared_mb) is not int
            or not 0 <= shared_mb <= 1024
            or beginning not in BEGINNINGS
            or not (chats_mb is None or (type(chats_mb) is int and 0 <= chats_mb <= 65536))
            or type(read_ahead) is not int
            or not 0 <= read_ahead <= 512
            or (read_ahead and chats_mb == 0)
            or not (_positive(chats_disk_mb, 1 << 20))
            or (chats_dir is not None and chats_mb == 0)
            or type(draft_rows) is not int
            or draft_rows not in (0, 16384, 32768, 65536, 131072)
            or type(gpu_select) is not bool
            or type(replay) is not bool
            or type(retain_first) is not bool
            or (retain_first and not replay)
            or fast_engine not in modes.ENGINES
        ):
            raise ValueError("Invalid native engine settings")
        path = Path(model).absolute()
        if not path.is_file():
            raise ValueError("Missing model")
        if draft_model is not None:
            draft_model = Path(draft_model).absolute()
            if not draft_model.is_file():
                raise ValueError("Missing draft model")
        self._routes = {}
        self._route_depths = {}
        self._settings = dict(
            backend=backend,
            variant=variant,
            context=context,
            predictor=predictor,
            depth=depth,
            cache_mb=cache_mb,
            shared_mb=shared_mb,
            beginning=beginning,
            chats_mb=chats_mb,
            read_ahead=read_ahead,
            chats_dir=chats_dir,
            gpu_select=gpu_select,
            plugin=plugin,
            draft_rows=draft_rows,
            replay=replay,
            retain_first=retain_first,
            draft_model=draft_model,
            draft_sure=draft_sure,
            draft_costs=draft_costs,
            batch=batch,
        )
        self.model = path
        self.plugin = plugin
        self.context = context
        self.predictor = predictor
        self.cache_mb = cache_mb
        self.shared_mb = shared_mb
        self.beginning = beginning
        self.chats_mb = chats_mb
        self._room = None       # what one chat needs in our own engine, once it is asked for
        self.read_ahead = read_ahead
        self.chats_dir = None if chats_dir is None else Path(chats_dir).expanduser().resolve()
        self.chats_disk_mb = chats_disk_mb
        self._depth = depth  # as the user set it
        self.gpu_select = gpu_select
        self.last_result = None
        self._lock = threading.Lock()
        self._proc = None
        self._allow_untested = allow_untested
        self._fast_engine = fast_engine
        if mode == modes.AUTO:
            if allow_untested is not False:
                raise ValueError("allow_untested applies to fast mode only")
            mode, self._choice = modes.choose(backend, variant, path, " ".join(_chip()[1:]))
        if fast_engine == modes.METALPORT and mode != "fast":
            raise ValueError("MetalPort's own engine has fast mode only. " + (self._choice or 'Use mode="fast"'))
        self._begin(mode, self._prepare(mode, allow_untested))

    def _own_lacks(self):
        """What was asked for that our own engine does not have, or None."""
        opt = self._settings
        if self.plugin != "dflash2" or self.predictor not in ("mtp", "draft"):
            return "it needs a separate DFlash2 draft model. To get it, add --plugin dflash2 --predictor draft --draft-model FILE"
        more = [n for n in ("depth", "cache_mb", "shared_mb", "gpu_select", "draft_sure", "draft_costs", "batch") if opt[n]]
        return "it has no setting " + ", ".join(more) if more else None

    def _why_not_own(self):
        """Why our own engine is not even started, or None."""
        lacks = self._own_lacks()
        if self._fast_engine == modes.METALPORT:
            return lacks
        # First whether this Mac and model can have it at all: nobody should add a draft model for nothing.
        return self._left or modes.why_not_own(self.model, " ".join(_chip()[1:]), _macos()) or lacks

    def _begin(self, mode, prepared):
        """Starts the engine that answers in this mode. prepared is llama.cpp's, which is checked first, so the way back is ready."""
        self.engine_name, self.engine_reason = modes.LLAMA, None
        if mode == "fast" and self._fast_engine != modes.LLAMA:
            by_hand, switches = self._fast_engine == modes.METALPORT, self._switches
            try:
                why = self._why_not_own()
                if not why:
                    self._start(mode, self._prepare_own(prepared[0]), own=True)
                    self.engine_name = modes.METALPORT
                    return
            except (OSError, ValueError, TypeError, RuntimeError) as exc:       # TypeError: a first line that is JSON and no answer
                why = " ".join(str(exc).split()).rstrip(".") or type(exc).__name__
            if by_hand:
                raise RuntimeError("MetalPort's own engine did not start: " + why)
            self.engine_reason, self._switches = why, switches
        try:
            self._start(mode, prepared)
        except RuntimeError as exc:
            if no_room(exc) or no_room(self.engine_reason or ""):       # the first had no room, and now this one doesn't start
                raise NoRoom(f"{NO_ROOM}. {exc}") from exc
            raise

    def _prepare_own(self, fast):
        """The same as _prepare for our own engine. fast: the folder of llama.cpp's, which holds the Core ML models for long prompts if our own has no set of them."""
        root = modes.own(self._settings["backend"])
        self._share = None
        env = {k: v for k, v in os.environ.items() if k in OWN_SWITCHES or not k.startswith(("MP_", "LLAMA_"))}
        self._switches = [k + "=" + env[k] for k in sorted(env) if k in OWN_SWITCHES or k.startswith("CORE_")]
        env.update({k: v for k, v in _pieces(root if (root / "share").is_dir() else fast, {}).items() if k == "MP_SHARE"})
        self._share = env.get("MP_SHARE")
        env["MP_DRAFT_MODEL"] = str(self._settings["draft_model"])
        env["MP_ALIVE_MS"] = str(ALIVE*1000)
        return root, env, False

    def _prepare(self, mode, allow_untested=False):
        """Check the library of a mode against all settings. Starts nothing."""
        opt = self._settings
        if mode == "exact" and (opt["depth"] or 0) > EXACT_DEPTH:
            raise ValueError("Exact mode checks at most 7 drafted tokens at a time")
        root = modes.resolve(
            opt["backend"], opt["variant"], mode, self.model, allow_untested
        )
        gguf.check_binary(root, stock=False)
        manifest = root / (WORKER + ".json")
        if not manifest.is_file():
            raise ValueError("Run metalport gguf build-engine for this variant first")
        if json.loads(manifest.read_text()) != {
            name: gguf.sha(root / name) for name in (*LIBS, WORKER)
        }:
            raise ValueError("Engine library mismatch, rebuild the worker")
        env = {
            k: v
            for k, v in os.environ.items()
            if k in SWITCHES or not k.startswith(("MP_", "LLAMA_"))
        }
        self._switches = [k + "=" + env[k] for k in SWITCHES if k in env]
        if opt["gpu_select"]:
            env["MP_ENGINE_GPU_SELECT"] = "1"
        # The b13044 verification builds expose this diagnostic string at
        # the multi-output dispatch site. Ordinary packed builds omit it.
        metal = (root / "libggml-metal.1.dylib").read_bytes()
        can_verify = b"MP_VERIFY_WIDTH" in metal
        # What the library does with a check of drafted rows. Without it exact mode does not draft.
        env["MP_ENGINE_ROUTES"] = "rows" if can_verify else ""
        if b"MP_LIVE_PLANES" in metal:
            env["MP_LIVE_PLANES"] = "1"
        if b"mp_prepare_q8" in metal:
            if b"MP_LOAD_PLANES" not in (root / WORKER).read_bytes():
                raise ValueError("Rebuild the worker with Q8 plane support")
            env["MP_LOAD_PLANES"] = "1"
        if opt["draft_rows"]:
            if b"MP_DRAFT_ROWS" not in metal:
                raise ValueError("This build has no draft head shortlist")
            env["MP_DRAFT_ROWS"] = str(opt["draft_rows"])
        if opt["replay"]:
            if b"MP_DRAFT_REPLAY" not in (root / "libllama.1.dylib").read_bytes():
                raise ValueError("This build has no draft replay support")
            env["MP_DRAFT_REPLAY"] = "all"
        if opt["retain_first"]:
            if b"MP_MTP_RETAIN_FIRST" not in (root / WORKER).read_bytes():
                raise ValueError("Rebuild the worker to retain the first draft row")
            env["MP_MTP_RETAIN_FIRST"] = "1"
        env.update(_limits(metal, env))
        env.update(_pieces(root, env))
        env.update(_without_graphs(env))
        batch = opt["batch"]
        if not batch and mode == "fast" and self.plugin == "dflash2" and _chip_is_m2():
            batch = DRAFT_BATCH
        if batch:
            env["MP_ENGINE_BATCH"] = str(batch)
        if opt["draft_model"]:
            if b"MP_DRAFT_MODEL" not in (root / WORKER).read_bytes():
                raise ValueError("Rebuild the worker to use a separate draft model")
            env["MP_DRAFT_MODEL"] = str(opt["draft_model"])
            env["MP_DRAFT_SURE"] = str(opt["draft_sure"])
            if opt["draft_costs"]:
                env["MP_DRAFT_COSTS"] = ",".join(map(str, opt["draft_costs"]))
        return root, env, can_verify

    def _start(self, mode, prepared, own=False):
        """Load the model in a new worker. Our own engine has a time limit. If it fails, its process has ended when this returns, so that two never hold the model."""
        root, env, self.can_verify = prepared
        self._log = tempfile.TemporaryFile()
        self._proc = self._lanes = None
        self.switched_off = ()
        if own:
            self.listen()
            self._follower = Follower(self._log, self.messages)
        self.mode = mode
        # The most tokens of one draft. A separate draft model picks the depth itself up to this limit.
        usual = 3
        if self.plugin == "dflash2":
            usual = EXACT_DEPTH if mode == "exact" else FAST_DEPTH
        self.depth = self._depth or usual
        self._routes = {}
        self._route_depths = {}
        late = None
        try:
            self._proc = subprocess.Popen(
                [
                    root / WORKER,
                    self.model,
                    str(self.context),
                    str(self.depth),
                    self.plugin,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._log,
                env=env,
            )
            if own:
                late = _Late(self._proc, OWN_START)
            self.capabilities = self._read()
            if not isinstance(self.capabilities, dict) or self.capabilities.get("protocol") != 2 or (own and self.capabilities.get("engine") != "own"):
                raise RuntimeError("Incompatible native engine")
            self.capabilities["mode"] = mode
            # Qwen4 leaves little room on a 32 GB Mac. Its own predictor needs no second model.
            gpu = self.capabilities.get("gpu_memory")
            if gpu and gpu["used"] >= gpu["most"] > 0 and self.plugin == "dflash2" and self.capabilities.get("hybrid"):
                raise RuntimeError(
                    f"This model with a separate draft model and a context of {self.context} tokens needs more than the "
                    f"{gpu['most']:.0f} GB that macOS recommends for the graphics chip here. Use a smaller context, or the "
                    "model's own predictor (--plugin qwen4-mtp --predictor mtp)."
                )
            if self.chats_dir and mode == "fast":
                if not self.capabilities.get("chats_folder"):
                    raise RuntimeError("Chats of this model cannot be kept in files yet" if self.capabilities.get("engine") == "own" else "Rebuild the worker to keep chats in files")
                # The worker's manifest holds the hashes of all its libraries. Files of another build are not loaded.
                build = gguf.sha(Path(root) / (modes.OWN_LABEL if own else WORKER + ".json"))
                self._tell(dict(chats_folder=str(self.chats_dir), most_mb=self.chats_disk_mb, build=build))
            if self.beginning == "on" or (
                self.beginning == "auto" and (mode == "fast" or modes.keeps_scores_when_split(self.model, " ".join(_chip()[1:])))
            ):
                draft = self.predictor in ("mtp", "draft")
                self._ask_beginning(dict(rounded=mode == "fast", predictor="mtp" if draft else "direct"))
            if self.capabilities.get("turns"):
                proc = self._proc
                self._lanes = _Lanes(proc, lambda: self._read(proc), self._quiet if own and self.capabilities.get("alive") else None)
            if late and late.stop():
                raise RuntimeError(late.why)
        except BaseException as exc:
            if late and late.stop():
                self.close()
                raise RuntimeError(late.why) from exc
            self.close()
            raise

    def _quiet(self, text, ended):
        self.hangs += ended
        self.messages.add(text, always=True)

    @property
    def _own_chats(self):
        """Our own engine keeps one limit for all chats, also for those that answer, and refuses a question that can't fit. So it gets at least what one chat may need. And that, if it is more than was wanted."""
        if self._room is None:
            self._room = modes.room_for_a_chat(self.model, self.context)
        least, usual = self._room
        wanted = self.chats_mb
        if wanted == 0 or least <= (usual if wanted is None else wanted):
            return (-1 if wanted is None else wanted), None
        return least, least

    def _chats_limit(self):
        """MiB for kept chats as the worker takes it, -1 for its own choice."""
        if self.mode != "fast":
            return 0
        if self.engine_name == modes.METALPORT:
            return self._own_chats[0]
        if self.chats_mb is not None:
            return self.chats_mb
        return -1 if self.chats_dir or self.read_ahead or modes.keeps_chats(self.model, " ".join(_chip()[1:])) else 0

    def _ask_beginning(self, ask):
        """Let the worker read the template's own beginning when it has nothing to do, or stop that with None. It answers at once."""
        if not self.capabilities.get("beginning"):
            return  # an older worker
        self._tell(dict(beginning=ask))

    def _tell(self, setting):
        if self._lanes:
            return self._lanes.ask(setting, numbered=False)()
        self._proc.stdin.write(json.dumps(setting).encode() + b"\n")
        self._proc.stdin.flush()
        return self._read()

    @property
    def several(self):
        """Whether this engine answers several requests at once, each from a thread of its own."""
        return self._lanes is not None

    def _read(self, proc=None):
        line = (proc or self._proc).stdout.readline()
        if not line:
            self._log.seek(0, os.SEEK_END)
            self._log.seek(max(0, self._log.tell() - 1024))
            raise RuntimeError(
                "Worker exited early. " + self._log.read().decode(errors="replace")
            )
        data = json.loads(line)
        if "error" in data:
            # The native graph API only reports a generic status. Metal writes
            # the specific failure to stderr before the worker exits. Avoid
            # surfacing unrelated log contents or retrying a partial stream.
            if data["error"] == "graph execution failed":
                self._log.seek(0, os.SEEK_END)
                self._log.seek(max(0, self._log.tell() - (1 << 20)))
                log = self._log.read()
                advice = "Free memory before starting a new engine or use a smaller context."
                if any(sign in log for sign in OUT_OF_MEMORY):
                    raise RuntimeError("Metal ran out of unified memory during graph execution. " + advice)
                left = _memory_left()
                if left < 15:       # Metal does not always say why
                    raise RuntimeError(f"Graph execution failed, probably for lack of memory: only {left}% is free. " + advice)
            raise RuntimeError(data["error"])
        if "switched_off" in data:        # our own engine, in any line: all parts that are off now
            self.switched_off = _names(data["switched_off"])
        return data

    @property
    def drafting_off(self):
        """Why this engine generates directly although a predictor is set, or None."""
        why = self.capabilities.get("unproven_drafting")
        if self.mode != "exact" or self.predictor == "direct" or not why:
            return None
        return (
            f"Drafting is off: exact scores are not proven for it with {why}. "
            "--mode fast allows drafting."
        )

    @property
    def _reads_alone(self):
        """Our own engine with Qwen4 would read long prompts on the Neural Engine too, but this installation lacks the models for it. Anything else that keeps them from working the engine itself reports after a minute."""
        if self.engine_name != modes.METALPORT or not str(self.capabilities.get("neural_engine") or "").startswith("prompts from"):
            return None
        missing = [n for n in modes.OWN_MODELS if not (Path(self._share or "/nowhere") / n).is_dir()]
        if not missing:
            return None
        return f"Long prompts are read without the Neural Engine or with less of it, so more slowly: {len(missing)} of its {len(modes.OWN_MODELS)} Core ML models for Qwen4 are missing in this installation."

    @property
    def notices(self):
        """What a user should read at start: parts of this mode that are off here."""
        test = "Test switches are set: " + ", ".join(self._switches) if self._switches else None
        who = None
        if self.engine_name == modes.METALPORT:
            who = "MetalPort's own engine answers." + (f" Kernels that this Mac cannot make, so slower ways are used: {', '.join(self.left_out)}." if self.left_out else "")
        elif self.engine_reason:
            who = f"llama.cpp's engine answers, not MetalPort's own: {self.engine_reason}."
        more = None
        if self.engine_name == modes.METALPORT and self._own_chats[1]:
            more = (f"Chats may take up to {self._own_chats[1]} MiB" + (f" instead of {self.chats_mb}" if self.chats_mb else "") +
                    f": one chat alone may need that at a context of {self.context} tokens. A smaller context needs less.")
        return [n for n in (self._choice, who, self._reads_alone, more, self.capabilities.get("notice"), self.drafting_off, test) if n]

    def _exchange(self, req, result=None, stop=None):
        lanes = self._lanes
        if lanes:
            yield from self._beside(lanes, req, result, stop or Stop())
            return
        if not self._lock.acquire(blocking=bool(self._left)):       # those who asked our own engine side by side now wait for each other
            raise RuntimeError("Engine is busy")
        completed = running = False
        stop = stop or Stop()
        if self.capabilities.get("cancel"):     # an older worker cannot
            req["id"] = 1       # one request at a time, and the worker ignores what comes too late

        def cancel():
            try:
                self._proc.stdin.write(json.dumps(dict(cancel=req["id"])).encode() + b"\n")
                self._proc.stdin.flush()
            except (OSError, ValueError):
                pass        # the worker stopped, and reading says why

        try:
            self.last_result = None
            if self._proc is None:
                raise RuntimeError("Engine is closed")
            try:
                self._proc.stdin.write(json.dumps(req).encode() + b"\n")
                self._proc.stdin.flush()
            except OSError:
                # The worker stopped since the last request. Its log says why.
                self._read()
                raise RuntimeError("Worker exited early") from None
            running = True
            if "id" in req:
                stop._use(cancel)

            def ended():
                nonlocal completed
                completed = True
                stop._use(None)
            yield from self._texts(self._read, req, result, ended)
        except GeneratorExit:
            # Nobody reads on. The worker ends this answer and is ready for the next one.
            if running and "id" in req:
                stop.set()
                while "bytes" in self._read():
                    pass
                completed = True
            raise
        finally:
            try:
                stop._use(None)
                if not completed:
                    self.close()
            finally:
                self._lock.release()

    def _texts(self, read, req, result, ended):
        """The texts of one answer from the worker's lines. ended is called before the last of them."""
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        while "bytes" in (event := read()):
            if "parts" in event:
                # reasoning_content comes before content.
                yield from sorted(event["parts"].items(), reverse=True)
                continue
            piece = decoder.decode(bytes(event["bytes"]))
            if piece:
                yield ("content", piece) if req.get("reasoning") else piece
        ended()
        if "invalid" in event:
            raise ValueError(event["invalid"])
        if not req.get("reset"):
            if result is not None:
                result.update(event)
            self.last_result = event
            tail = decoder.decode(b"", final=True)
            if tail:
                yield ("content", tail) if req.get("reasoning") else tail

    def _beside(self, lanes, req, result, stop):
        """The same as _exchange in a worker that does several at once."""
        if self._proc is None:
            raise RuntimeError("Engine is closed")
        numbered = not req.get("reset")
        read = lanes.ask(req, numbered)
        if numbered:
            stop._use(lambda: lanes.cancel(req["id"]))
        try:
            yield from self._texts(read, req, result, lambda: stop._use(None))
        except BaseException:       # nobody reads on, and the worker drops the rest
            stop.set()
            raise
        finally:
            stop._use(None)

    def _request(
        self, prompt, max_tokens, predictor, *, audit=False, ids=False, reasoning=None, cache_salt=None, choice=None, stop_texts=None
    ):
        mode = self.predictor if predictor is None else predictor
        if mode == "draft":
            mode = "mtp"  # the worker's name for its draft plugin
        if (
            mode not in PREDICTORS
            or not _positive(max_tokens, self.context - 1)
            or (audit and self.gpu_select)
            or reasoning not in (None, *REASONING)
            or not (cache_salt is None or isinstance(cache_salt, str))
        ):
            raise ValueError("Invalid generation settings or GPU score audit")
        if ids:
            if (
                not isinstance(prompt, list)
                or not prompt
                or len(prompt) + max_tokens > self.context
                or any(
                    type(i) is not int or not 0 <= i < self.capabilities["vocab"]
                    for i in prompt
                )
            ):
                raise ValueError("Invalid token input")
        req = dict(
            max_tokens=max_tokens,
            predictor=mode,
            cache_mb=self.cache_mb,
            shared_mb=self.shared_mb,
            chats_mb=self._chats_limit(),
            read_ahead=self.read_ahead,
            rounded=self.mode == "fast",
            exact=self.mode == "exact",
            audit=audit,
        )
        if self._depth:
            req["depth"] = self._depth
        if mode == "mtp" and self.plugin == "none":
            raise ValueError("Explicitly select a compatible draft plugin")
        if mode == "auto":
            req["routes"] = (
                self._routes if self.can_verify and not self.cache_mb else {}
            )
            if req["routes"] and self._route_depths:
                req["route_depths"] = self._route_depths
        if (
            mode not in ("direct", "auto")
            and not self.can_verify
            and self.mode == "exact"
        ):
            raise ValueError("Speculation requires the dedicated verification backend")
        req["ids" if ids else "messages"] = prompt if ids else _messages(prompt)
        if reasoning:
            req["reasoning"] = reasoning
        if cache_salt:
            req["cache_salt"] = cache_salt
        choice = token_choice(choice or {})
        if choice and not self.samples:
            raise ValueError("This engine always takes the best token")
        if stop_texts:
            if not self.capabilities.get("stop_texts"):
                raise ValueError("This engine knows no stop texts")
            req["stop_texts"] = list(stop_texts)
        return dict(req, **choice)

    def listen(self, say=None):
        """say gets each message of our own engine as it comes, first those so far. At most 20 a minute, then their number."""
        self.messages = self.messages or Messages()
        if say:
            self.messages.listen(say)

    @property
    def left_out(self):
        """Kernel files of our own engine that this Mac cannot compile. It uses slower ways instead."""
        return _names(self.capabilities.get("left_out"))

    @property
    def samples(self):
        """Whether answers may have a temperature, see generate."""
        return bool(self.capabilities.get("samples"))

    def generate(self, prompt, *, max_tokens=512, predictor=None, reasoning=None, cache_salt=None, choice=None, stop_texts=None, stop=None, result=None):
        """Return the raw text. With reasoning set, last_result["message"] may hold
        the reasoning and the answer apart, see stream. A Stop given as stop can end it early. A dict given as result gets what last_result
        gets, which is that of another request if several run at once. choice: a dict with any of temperature, top_p, top_k and seed, for engines
        with samples. Without a temperature the best token is always taken, and the others have no effect. Without a seed each answer has its own.
        stop_texts: the answer ends before the first of these texts. They are looked for behind the reasoning, if that comes apart."""
        req = self._request(prompt, max_tokens, predictor, reasoning=reasoning, cache_salt=cache_salt, choice=choice, stop_texts=stop_texts)
        result = {} if result is None else result
        list(self._exchange(req, result, stop))
        return result["text"]

    def generate_ids(
        self,
        ids,
        *,
        max_tokens=512,
        predictor=None,
        audit=False,
        stop_eos=True,
        depth=None,
    ):
        """Return token IDs, timings and optionally the digest of retained scores."""
        if type(audit) is not bool or type(stop_eos) is not bool:
            raise ValueError("Expected boolean audit and stop_eos options")
        req = self._request(ids, max_tokens, predictor, audit=audit, ids=True)
        if depth is not None:
            if not _positive(depth, self.depth) or req["predictor"] == "auto":
                raise ValueError(
                    "Use a positive depth within the worker limit for an explicit predictor"
                )
            req["depth"] = depth
        req["stop_eos"] = stop_eos
        req["classify"] = True
        result = {}
        list(self._exchange(req, result))
        return result

    def calibrate(
        self, samples, *, max_tokens, predictor="lookup", repeats=5, depths=None
    ):
        """Measure independent token prompts on the resident model. Only
        qualifying workload classes can be used by predictor='auto'."""
        from .engine_benchmark import compare, qualify, qualify_depths

        predictor = "mtp" if predictor == "draft" else predictor
        if self.mode != "exact":
            raise ValueError("Calibration compares exact answers. Use exact mode")
        if (
            self.cache_mb
            or not self.can_verify
            or self.gpu_select
            or predictor not in ("lookup", "mtp", "adaptive")
        ):
            raise ValueError("Use host selection, fresh inputs and a proposal source")
        if type(repeats) is not int or repeats < 5:
            raise ValueError("Calibration requires at least five pairs")
        self._routes = {}
        self._route_depths = {}
        if depths is None:
            reports = [
                compare(self, ids, max_tokens, predictor, repeats) for ids in samples
            ]
            self._routes = qualify(reports)
            return reports
        if not self.capabilities.get("route_depths"):
            raise ValueError("Rebuild the worker to calibrate multiple depths")
        choices = tuple(depths)
        if (
            not choices
            or not all(_positive(d, self.capabilities["max_depth"]) for d in choices)
            or len(set(choices)) != len(choices)
        ):
            raise ValueError("Choose distinct positive depths within the worker limit")
        reports = []
        for i, ids in enumerate(samples):
            for depth in choices[::-1] if i % 2 else choices:
                reports.append(
                    compare(self, ids, max_tokens, predictor, repeats, depth=depth)
                )
        self._routes, self._route_depths = qualify_depths(reports)
        return reports

    @property
    def routes(self):
        return self._routes.copy()

    @property
    def route_depths(self):
        """Measured proposal limits per workload. Absent routes use direct generation."""
        return self._route_depths.copy()

    def stream(self, prompt, *, max_tokens=512, predictor=None, reasoning=None, cache_salt=None, choice=None, stop_texts=None, stop=None, result=None):
        """Yield pieces of the raw text. stop_texts: see generate. No piece ever has a part of one.

        With reasoning set, yield ("reasoning_content" or "content", text) instead.
        "auto" separates the two for models whose chat template supports reasoning,
        such as Muse Glimmer and Qwen3.5. "split" also reads the answers of all
        other models with their chat format. "raw" never does. A worker built before
        this option existed returns raw text as content.
        A Stop given as stop can end the answer early. So does closing this generator, if the worker can do that. choice and result: see generate.
        """
        req = self._request(prompt, max_tokens, predictor, reasoning=reasoning, cache_salt=cache_salt, choice=choice, stop_texts=stop_texts)
        req["stream"] = True
        return self._exchange(req, result, stop)

    def set_mode(self, mode, *, allow_untested=False):
        """Reload the model in the other mode. Drops saved prompts and routes.

        The new library is checked before the running worker stops. The old
        worker must release its memory before the new one loads the model.
        """
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Engine is busy")
        try:
            if self._proc is None:
                raise RuntimeError("Engine is closed")
            if self._lanes and self._lanes.running:
                raise RuntimeError("Engine is busy")
            prepared = self._prepare(mode, allow_untested)
            if mode != self.mode:
                self.close()
                self._begin(mode, prepared)
            self._allow_untested = allow_untested
            self._choice = None     # the user's own choice now
        finally:
            self._lock.release()

    def reopen(self):
        """Load the model again if the worker stopped. Returns whether it had to.

        Checks the library again. Drops saved prompts and measured routes. If it was MetalPort's own engine and
        fast_engine is "auto", llama.cpp's goes on from here until this Engine ends. Only if our own had gone silent, it gets one more chance.
        """
        # With several requests at once the first of them starts it, and the others wait for that.
        if not self._lock.acquire(blocking=bool(self.capabilities.get("turns") or self._left)):
            raise RuntimeError("Engine is busy")
        try:
            if self._proc is not None and self._proc.poll() is None and not (self._lanes and self._lanes.ended):
                return False
            silent, before = self._lanes and self._lanes.silent_at, self._silent_at
            self._silent_at = silent or before
            if self._proc is None or self.engine_name != modes.METALPORT or self._fast_engine != modes.AUTO:
                pass
            elif silent:        # it may start again once
                if before is not None and silent - before < AGAIN:
                    self._left = f"it gave no sign of life for {QUIET} seconds, twice within {AGAIN//60} minutes"
            else:
                self._left = "it stopped while it ran" + (f" ({self._lanes.why})" if self._lanes and self._lanes.why else "")
            self.close()
            self._begin(self.mode, self._prepare(self.mode, self._allow_untested))
            return True
        finally:
            self._lock.release()

    def reset(self):
        """Forget saved prompts, chats and measured routes."""
        list(self._exchange({"reset": True}))
        self._routes = {}
        self._route_depths = {}

    def close(self):
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            if self._lanes:
                self._lanes.close()
            proc.stdout.close()
        follower, self._follower = self._follower, None
        if follower:
            follower.stop()
        self._log.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
