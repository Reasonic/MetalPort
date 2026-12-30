"""Does this version work on this Mac? Exact mode against official llama.cpp, the local server, and the PyTorch side.

python -m validation.gguf.beta_check --backend BACKEND --model MODEL.gguf --out NEW.json --use-gpu [--soak MINUTES] [--steps STEP ...]

BACKEND comes from build_modes, with its stock folder. Uses the GPU for about two minutes with a 0.8B model. Without --use-gpu it only says
what it would do. Every step must pass:
  scores   the bits of all score rows, the same worker with our Metal library and with the one of llama.cpp, three prompt lengths
  tokens   the answer to one chat, input and output tokens and text, against the official llama-server
  server   one chat in one piece, streamed, and again after the worker was killed: always the same text
  soak     only with --soak: chats one after another. Always the same text, and the worker's memory grows by less than 5% after the first minute
  pytorch  a small CUDA script through "metalport run" on the GPU. The script checks its own result
The report has no paths, prompts or names. MP_M2_UNIT=1 in front of the command also tests the M2 kernels on an M1, M3 or M4.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

from metalport import Engine
from metalport.gguf import backend as gguf, service
from metalport.gguf.engine import SWITCHES

ROOT = Path(__file__).resolve().parents[2]
LENGTHS = (40, 700, 2100)       # below and above the length from which prompts use their own kernels
QUESTION = "Name three uses of fresh basil, one short sentence each."
COUNT = 48
STEPS = ("scores", "tokens", "server", "pytorch")
CUDA = """import torch
x = torch.arange(12, dtype=torch.float32).reshape(3, 4).cuda()
layer = torch.nn.Linear(4, 2).cuda()
with torch.no_grad():
    layer.weight.fill_(0.5); layer.bias.fill_(1.0)
    y = layer(x)
want = x.cpu().sum(1, keepdim=True).expand(3, 2)*0.5 + 1
assert y.device.type != "cpu", y.device
assert torch.equal(y.cpu(), want), y
print("ok", y.device.type)
"""


def digests(folder, model, prompts):
    """Digest of all score rows and the tokens per prompt, straight from the worker in this folder."""
    env = {k: v for k, v in os.environ.items() if k in SWITCHES or not k.startswith(("MP_", "LLAMA_", "GGML_"))}
    p = subprocess.Popen([folder / "metalport-engine", model, "4096", "3", "none"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env)
    try:
        vocab, res = json.loads(p.stdout.readline())["vocab"], []
        for n in prompts:
            ids = [(i*i + 7*i) % min(vocab - 1, 20000) + 1 for i in range(n)]
            p.stdin.write(json.dumps(dict(ids=ids, max_tokens=COUNT, predictor="direct", audit=True, stop_eos=False, cache_mb=0, depth=3)).encode() + b"\n")
            p.stdin.flush()
            r = json.loads(p.stdout.readline())
            res.append(dict(prompt=n, scores=r["scores_sha256"], tokens=r["tokens"], prompt_ms=r["stats"]["prompt_ms"], decode_ms=r["stats"]["decode_ms"]))
        return res
    finally:
        p.stdin.close()
        p.wait(30)


def scores(root, model):
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        plain = Path(tmp) / "plain"
        shutil.copytree(root / "packed", plain, symlinks=True)
        lib = (plain / "libggml-metal.1.dylib").resolve().name
        shutil.copy2(root / "stock" / lib, plain / lib)
        want, got = digests(plain, model, LENGTHS), digests(root / "packed", model, LENGTHS)
    rows = [dict(prompt=a["prompt"], same_scores=a["scores"] == b["scores"], same_tokens=a["tokens"] == b["tokens"],
                 prompt_speed=round(a["prompt_ms"]/b["prompt_ms"], 3), write_speed=round(a["decode_ms"]/b["decode_ms"], 3)) for a, b in zip(want, got)]
    return dict(ok=all(r["same_scores"] and r["same_tokens"] for r in rows), rows=rows)


def tokens(root, model):
    """One after the other. Two copies of a 9B model do not fit on a 16 GB Mac, and then llama-server reports a compute error."""
    want = gguf._complete(model, root, "stock", QUESTION, 4096, COUNT)
    with Engine(model, backend=root, context=4096) as engine:
        text = engine.generate(QUESTION, max_tokens=COUNT)
        r = engine.last_result
    return dict(ok=want == (r["input_ids"], r["tokens"], text), written=len(r["tokens"]))


def chat(port, stream=False):
    body = dict(messages=[dict(role="user", content=QUESTION)], max_tokens=COUNT, stream=stream)
    q = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(q, timeout=600) as r:
        raw = r.read().decode()
    if not stream:
        found = [json.loads(raw)["choices"][0]["message"]]
    else:
        if not raw.endswith("data: [DONE]\n\n"):
            raise RuntimeError("The stream broke")
        found = [json.loads(line[6:])["choices"][0]["delta"] for line in raw.splitlines() if line.startswith("data: {")]
    return ["".join(d.get(k) or "" for d in found) for k in ("reasoning_content", "content")]


def memory(pid):
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True))


def server(engine, minutes=0):
    """The server step, and the soak step if it has minutes."""
    http = service.make_server(engine, 0)
    thread = threading.Thread(target=http.serve_forever)
    thread.start()
    try:
        first, streamed = chat(http.server_port), chat(http.server_port, True)
        old = engine._proc.pid
        engine._proc.kill()
        engine._proc.wait()
        again = chat(http.server_port)
        res = dict(server=dict(ok=any(first) and first == streamed == again and engine._proc.pid != old, streamed=first == streamed, after_crash=first == again))
        if minutes:
            start, n, same, base = time.monotonic(), 0, True, None
            while time.monotonic() - start < 60*minutes:
                same &= chat(http.server_port, n % 2 == 1) == first
                n += 1
                if base is None and time.monotonic() - start > min(60, 20*minutes):
                    base = memory(engine._proc.pid)
            grown = memory(engine._proc.pid)/(base or memory(engine._proc.pid)) - 1
            res["soak"] = dict(ok=same and grown < 0.05, chats=n, memory_growth=round(grown, 4))
        return res
    finally:
        http.shutdown()
        thread.join()
        http.server_close()


def pytorch(device="mps"):
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "small.py"
        script.write_text(CUDA if device == "mps" else CUDA.replace('assert y.device.type != "cpu", y.device\n', ""))
        env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTORCH_ENABLE_MPS_FALLBACK": "0"}
        p = subprocess.run([sys.executable, "-B", "-m", "metalport", "run", "--device", device, script], capture_output=True, text=True, timeout=300, env=env, cwd=tmp)
    return dict(ok=p.returncode == 0 and ("ok " + device) in p.stdout, code=p.returncode, **({} if p.returncode == 0 else dict(error=p.stderr[-300:])))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("backend", "model", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS, help="to repeat a part of the check")
    p.add_argument("--soak", type=float, default=0, metavar="MINUTES")
    a = p.parse_args(argv)
    if a.soak and "server" not in a.steps:
        p.error("--soak belongs to the server step")
    if a.out.exists():
        p.error("Choose a new --out file")
    if not a.use_gpu:
        print("This would run " + ", ".join([*a.steps] + ["soak"]*bool(a.soak)) + " on the GPU. Add --use-gpu to start.")
        return 2
    root, model = a.backend.resolve(), a.model.resolve()
    res = dict(chip=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(), macos=platform.mac_ver()[0], model=model.name,
               metal=gguf.sha(root / "packed/libggml-metal.1.dylib"), worker=gguf.sha(root / "packed/metalport-engine"),
               switches={k: os.environ[k] for k in SWITCHES if k in os.environ}, steps={})
    steps = res["steps"]

    def step(name, run):
        start = time.monotonic()
        try:
            new = run()
        except Exception as exc:      # one failed step must not hide the others
            new = {name: dict(ok=False, error=f"{type(exc).__name__}: {str(exc)[-300:]}")}
        for key, value in (new if name in new else {name: new}).items():
            steps[key] = value
        print(name, "passed" if steps[name]["ok"] else "FAILED", f"{time.monotonic() - start:.0f} s", flush=True)

    def serve():
        with Engine(model, backend=root, context=4096) as engine:
            return server(engine, a.soak)

    runs = dict(scores=lambda: scores(root, model), tokens=lambda: tokens(root, model), server=serve, pytorch=pytorch)
    for name in STEPS:
        if name in a.steps:
            step(name, runs[name])
    needed = [*a.steps] + ["soak"]*bool(a.soak)
    res["ok"] = all(steps.get(n, {}).get("ok") for n in needed)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print("PASSED" if res["ok"] else "FAILED")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
