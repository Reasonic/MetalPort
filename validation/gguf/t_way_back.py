"""What the worker on our own engine does where it can't work: python t_way_back.py FOLDER MODEL.gguf DRAFT.gguf PART...     FOLDER: a build of build_own.sh

It has to say {"error": reason} as its first line and end with 1, quickly and without a crash, or to answer correctly. The server then starts llama.cpp.
  files     damaged, cut off and other model files. They are made from MODEL's beginning with nothing but zeros behind it, so they need no room
  places    missing and damaged kernels, too little memory, a chip before the M1. Nothing is loaded
  kernel    a kernel that is missing, or compiles but can't be made for this chip: both only show when the model is loaded
  chips     the same question on this Mac, as an M1 and an M4 with fewer ways, and with kernels compiled as on macOS 13, 14 and 15. It needs the graphics chip, about 15 s for each of them.
            older and systems: one half of it each
Simulated: CORE_AS gives the engine an older chip's list of features, but the chip calculates as the one it is. CORE_METAL compiles the kernels as an older Metal version, but with this system's compiler.
"""
import json
import os
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

FOLDER, MODEL, DRAFT = Path(sys.argv[1]).resolve(), *sys.argv[2:4]
PARTS = sys.argv[4:]
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
faults = []


class Head:
    """Everything in front of a file's weights, with the places of its keys' values and of each weight's name and format."""

    def __init__(self, path):
        self.size = os.path.getsize(path)
        self.keys, self.weights = {}, {}
        with open(path, "rb") as f:
            number = lambda kind: struct.unpack("<" + kind, f.read(struct.calcsize(kind)))[0]
            text = lambda: f.read(number("Q"))
            f.read(8)
            weights, keys = number("Q"), number("Q")
            for _ in range(keys):
                name, kind = text().decode(), number("I")
                self.keys[name] = (f.tell(), kind)
                if kind == 8:
                    text()
                elif kind == 9:
                    inner, n = number("I"), number("Q")
                    if inner == 8:
                        for _ in range(n):
                            text()
                    else:
                        f.seek(SIZES[inner]*n, 1)
                else:
                    f.seek(SIZES[kind], 1)
            for _ in range(weights):
                at = f.tell() + 8
                name = text().decode()
                for _ in range(number("I")):
                    number("Q")
                self.weights[name] = (at, f.tell())
                f.seek(12, 1)
            end = f.tell()
            f.seek(0)
            self.bytes = bytearray(f.read(end))

    def file(self, path, changes=(), size=None):
        data = bytearray(self.bytes)
        for at, new in changes:
            data[at:at + len(new)] = new
        size = self.size if size is None else size
        with open(path, "wb") as f:
            f.write(data[:size])
            f.truncate(size)
        return str(path)


STEP, ALL = 30, 235             # seconds for a start, an answer or an end, and for everything
running = None


def too_long(*_):
    if running:
        running.kill()
    print(f"NOT GOOD  it was stopped after {ALL} s", flush=True)
    os._exit(1)


signal.signal(signal.SIGALRM, too_long)
signal.alarm(ALL)


class Lines:
    """What a worker says, with a limit for the wait. Not with readline: it takes several lines at once, and select knows only what is still in the pipe."""

    def __init__(self, pipe):
        self.pipe, self.held, self.ended = pipe.fileno(), b"", False

    def next(self, until):
        """The next line, or None if it isn't there at that time, or b"" if the worker has ended."""
        while b"\n" not in self.held:
            if self.ended:
                return b""
            if not select.select([self.pipe], [], [], max(0, until - time.monotonic()))[0]:
                return None
            part = os.read(self.pipe, 1 << 16)
            self.held += part
            self.ended = not part
        line, self.held = self.held.split(b"\n", 1)
        return line


def begin(model, draft, **env):
    """The worker, its first line and how long that took."""
    global running
    log = tempfile.TemporaryFile()
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("MP_", "CORE_"))}
    began = time.monotonic()
    p = running = subprocess.Popen([FOLDER/"metalport-engine", model, "4096", "15", "dflash2"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env={**clean, "MP_DRAFT_MODEL": draft, "MP_ALIVE_MS": "2000", **env})
    p.lines = Lines(p.stdout)
    line = p.lines.next(began + STEP)
    return p, line or b"", time.monotonic() - began, log


def end(p, most):
    """Its exit code. After this it is gone in any case."""
    try:
        return p.wait(most)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        return "none, it had to be stopped"


def refused(name, wanted, model=MODEL, draft=DRAFT, most=3.0, **env):
    p, line, took, log = begin(model, draft, **env)
    try:
        said = json.loads(line)
    except ValueError:
        said = {}
    code = end(p, 5)
    log.seek(0)
    reason = said.get("error", "")
    good = code == 1 and re.search(wanted, reason) and "/" not in reason and took < most
    print(f"{'good' if good else 'NOT GOOD'}  {name}: {took:.2f} s, ended with {code}: {reason or repr(line[:200])}", flush=True)
    if not good:
        faults.append(name)
        print("   its log:", log.read()[-600:].decode(errors="replace"), flush=True)


QUESTION = [dict(role="user", content="The label says heron. Name the word on the label, then count from one to twenty in words.")]


def answers(name, same=None, left_out=None, **env):
    """Starts, answers one question, and its first words have to be right."""
    p, first, took, log = begin(MODEL, DRAFT, **env)
    info, result, why, pieces, asked = json.loads(first or b"{}"), {}, "", 0, time.monotonic()
    if info.get("protocol") == 2:
        p.stdin.write(json.dumps(dict(id=1, messages=QUESTION, max_tokens=260 if "Muse" in MODEL else 1500, stream=True, reasoning="raw", rounded=True, predictor="mtp", chats_mb=0)).encode() + b"\n")
        p.stdin.flush()
        while True:
            line = p.lines.next(asked + STEP)
            if not line:
                why = f"{'nothing more' if line is None else 'the worker ended'} after {time.monotonic() - asked:.1f} s and {pieces} pieces of text"
                break
            event = json.loads(line)
            if set(event) == {"alive"}:         # with MP_ALIVE_MS the worker says now and then that it still works. An older one never does
                continue
            if "bytes" not in event:
                result = event
                break
            pieces += 1
    took_answer = time.monotonic() - asked
    try:
        p.stdin.close()
    except OSError:
        pass
    code = end(p, 10)
    tokens = result.get("tokens", [])
    text = str(result.get("text", result or why))
    good = info.get("protocol") == 2 and code == 0 and "heron" in text.lower() and "nineteen" in text.lower()
    if left_out is not None:
        good = good and bool(info.get("left_out")) == left_out
    alike = next((i for i, (a, b) in enumerate(zip(tokens, same or [])) if a != b), min(len(tokens), len(same or [])))
    print(f"{'good' if good else 'NOT GOOD'}  {name}: ready after {took:.1f} s, {len(tokens)} tokens in {took_answer:.1f} s" + (f", the first {alike} as in the usual answer" if same else "") + f", first word {result.get('first_ms', 0):.0f} ms, left out: {info.get('left_out') or 'nothing'}", flush=True)
    if not good:
        faults.append(name)
        log.seek(0)
        print("   its first line:", first[:300], "\n   the answer:", text[-400:], "\n   its log:", log.read()[-800:].decode(errors="replace"), flush=True)
    return tokens


with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as place:
    place = Path(place)
    if "files" in PARTS:
        head, small = Head(MODEL), Head(DRAFT)
        second = MODEL.replace("-00001-of-00002", "-00002-of-00002") if "-00001-of-00002" in MODEL else None
        bad, next_to = place/("bad-00001-of-00002.gguf" if second else "bad.gguf"), place/"bad-00002-of-00002.gguf"
        if second:
            next_to.symlink_to(second)
        kind = lambda name, number: (head.weights[name + ".weight"][1], struct.pack("<I", number))
        value = lambda name, v: (head.keys[name][0], struct.pack("<" + {4: "I", 5: "i"}[head.keys[name][1]], v))
        name = lambda old, new: (head.weights[old + ".weight"][0], new.encode())         # as long as the old one
        at = head.keys["general.architecture"][0] + 8
        arch = head.bytes[at:at + 12] if head.bytes[at:at + 4] == b"muse" else head.bytes[at:at + 8]
        # a product, its other format by name and number, a weight of the last layer and its other name, a key and its other value
        product, other, number, last, renamed, key, new = {
            b"muse-glimmer": ("blk.3.attn_q", "IQ4_XS", 23, "blk.51.ffn_up", "blk.51.ffn_uq", "attention.sliding_window", 1024),
            b"qwen4exp": ("blk.3.ffn_down_exps", "IQ4_XS", 23, "blk.39.ffn_up_exps", "blk.39.ffn_uq_exps", "expert_used_count", 4),
        }[bytes(arch)]
        refused("no such file", "can't be opened", str(place/"none.gguf"))
        refused("a folder", "can't be opened", str(place))
        bad.write_bytes(b"")
        refused("an empty file", "not a GGUF", str(bad))
        bad.write_bytes(b"<html>not found</html>"*1000)
        refused("a web page instead of a model", "not a GGUF", str(bad))
        for share in (0.0001, 0.01, 0.5, 0.999999):
            refused(f"cut off after {share:.4%}", "incomplete|damaged", head.file(bad, size=int(head.size*share)))
        refused("only the last byte is missing", "incomplete", head.file(bad, size=head.size - 1))
        refused("another architecture", "can't do models of the kind", head.file(bad, [(at, bytes(arch[::-1]))]))
        # IQ4_NL takes as much room as Q4_K, so all places in the file stay right. In the other format they don't, then llama.cpp's reader, which loads the words, may be the first to refuse
        refused("one product in another format", f"{product} has the format IQ4_NL", head.file(bad, [kind(product, 20)]))
        refused("one with another size in the file", f"{product} has the format {other}|failed to load model", head.file(bad, [kind(product, number)]))
        refused("a format that nobody knows", "number format", head.file(bad, [kind(product, 99)]))
        refused("a weight is missing", last.split(".")[2] + "|" + renamed.split(".")[2], head.file(bad, [name(last, renamed)]))
        refused(f"another {key}", "another " + key, head.file(bad, [value(f"{arch.decode()}.{key}", new)]))
        refused("another number of layers", "another block_count|also has blk", head.file(bad, [value(f"{arch.decode()}.block_count", 37)]))
        # lists: the first value behind the list's kind and length
        for key, new in {b"muse-glimmer": [("attention.sliding_window_pattern", b"\0")], b"qwen4exp": [("attention.recurrent_layers", b"\0"), ("attention.compress_ratios", struct.pack("<I", 4)), ("ple.layers", struct.pack("<I", 2))]}[bytes(arch)]:
            refused(f"another {key}", "another " + key, head.file(bad, [(head.keys[f"{arch.decode()}.{key}"][0] + 12, new)]))
        if second:
            head.file(bad)
            table = Head(second)
            next_to.unlink()

            def beside(*change, **size):           # the good first file with a changed second one
                table.file(next_to, *change, **size)
                return str(bad)
            refused("the second file is missing", "can't be opened", str(bad))
            refused("the second file is cut off", "incomplete", beside(size=table.size//2))
            refused("only its last byte is missing", "incomplete", beside(size=table.size - 1))
            at, form = table.weights["per_layer_token_embd.weight"]
            refused("its table in another format", "n-gram|number format of per_layer", beside([(form, struct.pack("<I", 2))]))
            refused("its table has another name", "has no per_layer_token_embd", beside([(at, b"per_layer_token_embq")]))
            refused("the second file chosen instead of the first", "Choose the first one", second)
            next_to.unlink()
            next_to.symlink_to(MODEL)
            refused("the first file twice", "twice", str(bad))
        refused("no draft file", "can't be opened", draft=str(place/"none.gguf"))
        refused("the draft is cut off", "incomplete", draft=small.file(place/"small.gguf", size=small.size//2))
        refused("the model as its own draft", "draft model is not one", draft=MODEL)
    if "places" in PARTS or "kernel" in PARTS:
        def kernels(change):
            to = place/"kernels"
            shutil.rmtree(to, ignore_errors=True)
            shutil.copytree(FOLDER/"kernels", to)
            change(to)
            return str(to)
        def broken(*names):
            def change(to):
                for f in to.rglob("*.metal"):
                    if f.name in names:
                        f.write_text(f.read_text() + "\nkernel void broken( {\n")
            return change
    if "places" in PARTS:
        refused("no folder with kernels", "is missing", MP_KERNELS=str(place/"none"))
        refused("the common kernel file is missing", "is missing", MP_KERNELS=kernels(lambda to: (to/"core.metal").unlink()))
        refused("the common kernel file is damaged", "can be compiled", MP_KERNELS=kernels(lambda to: (to/"core.metal").write_text("{{{")), most=20)
        refused("Muse's plain kernels don't compile", "don't compile on this Mac: muse_plain.metal", MP_KERNELS=kernels(broken("muse_plain.metal")), most=20)
        # Each of them alone, also those of the other model: without one of its fast ways the engine must not answer, it could be slower than llama.cpp's
        for name in sorted(str(f.relative_to(FOLDER/"kernels")) for f in (FOLDER/"kernels").rglob("*.metal")):
            if name != "core.metal":
                refused(f"{name} doesn't compile", "don't compile on this Mac: " + re.escape(name.split("/")[-1]) + "$",
                        MP_KERNELS=kernels(lambda to: (to/name).write_text((to/name).read_text() + "\nkernel void broken( {\n")), most=20)
        if " M5" in subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout:
            refused("an M5 whose system can't compile the matrix unit's kernels", "don't compile on this Mac: .*unit", CORE_METAL="302", most=20)
        refused("too little memory for the graphics chip", "needs \\d+\\.\\d GB.*can use 12.0 GB", CORE_MEMORY="12,100", most=20)
        refused("other programs have the memory", "needs \\d+\\.\\d GB.*6.0 GB can be freed", CORE_MEMORY="100,6", most=20)
        refused("a chip before the M1", "M1", CORE_AS="6,8", most=20)
    if "kernel" in PARTS:
        def hungry(to):         # it asks for more memory in a group of threads than any chip has: compiled, but never made
            f = to/"round.metal"
            text = f.read_text()
            assert text.count("    threadgroup uint go;\n") == 1
            f.write_text(text.replace("    threadgroup uint go;\n", "    threadgroup uint go; threadgroup uint much[100000]; much[i] = place; real[0].x = much[place];\n"))
        small = Head(DRAFT)         # the draft is looked at behind the model
        refused("the draft was made for other layers", "another target_layers", draft=small.file(place/"small.gguf", [(small.keys["dflash.target_layers"][0] + 12, struct.pack("<I", 3))]), most=20)
        refused("no kernels for rounds", "no kernel (piece_gate|round_)", MP_KERNELS=kernels(lambda to: (to/"round.metal").unlink()), most=60)
        refused("a kernel can't be made for this chip", "kernels don't work on this Mac: (piece_gate|round_)", MP_KERNELS=kernels(hungry), most=60)
    CASES = dict(
        older=(("as an M1 (or M2)", dict(CORE_AS="7,8")), ("as an M1 on macOS 13", dict(CORE_AS="7,8", CORE_METAL="300"))),
        systems=(("as an M2 on macOS 14", dict(CORE_AS="8,10", CORE_METAL="301")), ("as an M4 Max on macOS 15", dict(CORE_AS="9,40", CORE_METAL="302"))),
    )
    if chosen := [c for part, cases in CASES.items() if {part, "chips"} & set(PARTS) for c in cases]:
        usual = answers("as it is", left_out=False)
        for name, env in chosen:
            answers(name, usual, **env)
print("FAILED: " + ", ".join(faults) if faults else "all good")
sys.exit(bool(faults))
