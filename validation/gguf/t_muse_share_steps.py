"""Tests of build_t_muse_share on Muse Glimmer: prompts on the GPU and the Neural Engine of a Mac without a matrix unit.

python -m validation.gguf.t_muse_share_steps STEP --backend BACKEND --share FOLDER --model MUSE_Q4_K.gguf --work FOLDER [--source LLAMA_CPP]
BACKEND comes from build_modes, FOLDER holds the library of museShare with fast mode's worker. Uses the GPU, except for models.
  models             writes the two Core ML models to WORK/models
  same               fast mode and museShare without its models: the same scores, so nothing else changed
  products           how many products of a 2,048-token prompt the Neural Engine shares (expected 153: gate, up and down of 51 layers.
                     The last layer needs the output rows only), and their time
  speed-TOKENS       reading speed, median of three, for fast mode, fast mode with the M2 kernels, and museShare
  kl-docs, kl-code   perplexity and KL divergence to stock over 4 chunks of 4,096 tokens
Limits, set before the first run on 30 December 2026: perplexity change plus two standard errors below 1% on both texts, as for the
builds of 29 December, and at least 1.35 times the reading speed of fast mode at 2,048 tokens.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

from .t_muse_steps import TEXTS, tokens

UNIT = {"MP_M2_UNIT": "1"}


@contextmanager
def worker(folder, model, context, env, log=subprocess.DEVNULL):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("MP_", "LLAMA_", "GGML_"))}
    p = subprocess.Popen([folder / "metalport-engine", model, str(context), "3", "none"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env={**clean, **env})
    try:
        json.loads(p.stdout.readline())

        def ask(ids, count, audit=False):
            p.stdin.write(json.dumps(dict(ids=ids, max_tokens=count, predictor="direct", audit=audit, stop_eos=False, cache_mb=0, depth=3)).encode() + b"\n")
            p.stdin.flush()
            r = json.loads(p.stdout.readline())
            if "stats" not in r:
                raise SystemExit(r)
            return r
        yield ask
    finally:
        p.stdin.close()
        p.wait(60)


def step(name, a):
    models = {**UNIT, "MP_SHARE": str(a.work / "models")}
    fast, share = a.backend / "fast", a.share
    if name == "models":
        from . import build_t_muse_share
        build_t_muse_share.models(a.work / "models", a.work / "tool")
        return sorted(p.name for p in (a.work / "models").iterdir())
    if name == "same":
        res = {}
        for arm, folder in (("fast", fast), ("share", share)):
            with worker(folder, a.model, 4608, UNIT) as ask:
                res[arm] = {n: ask(tokens(n), 9, True)["scores_sha256"] for n in (33, 700, 2048, 4101)}
        return dict(equal=res["fast"] == res["share"], **res)
    if name == "products":
        with tempfile.TemporaryFile("w+") as log:
            with worker(share, a.model, 4608, {**models, "MP_SHARE_TRACE": "1"}, log) as ask:
                ask(tokens(2048, 6), 1)
                log.seek(0, os.SEEK_END)
                mark = log.tell()
                r = ask(tokens(2048), 1)
            log.seek(mark)
            lines = [x.split() for x in log if x.startswith("MPTRACE SHARE")]
        times = {k: [float(x[7]) - float(x[6]) for x in lines if x[2] == k] for k in ("6656", "19968")}
        return dict(products=len(lines), on_the_cpu=sum(x[5] != "NE" for x in lines), ms={k: round(statistics.median(v), 2) for k, v in times.items() if v}, prompt_ms=r["stats"]["prompt_ms"])
    if name.startswith("speed-"):
        count, res = int(name.split("-")[1]), {}
        for arm, folder, env in (("fast", fast, {}), ("fast-m2", fast, UNIT), ("share", share, models)):
            with worker(folder, a.model, count + 512, env) as ask:
                ask(tokens(min(count, 2048), 6), 8)
                runs = [ask(tokens(count), 32)["stats"] for _ in range(3)]
            res[arm] = dict(tokens_per_second=[round(count/r["prompt_ms"]*1e3, 1) for r in runs], written=[round(r["decode_tps"], 2) for r in runs])
            print(arm, res[arm], flush=True)
        middle = {k: statistics.median(v["tokens_per_second"]) for k, v in res.items()}
        return dict(res, times_fast=round(middle["share"]/middle["fast"], 3))
    if name.startswith("kl-"):
        folder, files = TEXTS[name[3:]]
        res = {}
        with tempfile.TemporaryDirectory(dir=a.work) as t:
            t = Path(t)
            (t / "text").write_text("\n\n".join((a.source / folder / f).read_text() for f in files))
            (t / "main.cpp").write_text("int llama_perplexity(int, char **); int main(int c, char ** v) { return llama_perplexity(c, v); }")
            subprocess.run(["clang++", t / "main.cpp", a.backend / "stock/libllama-perplexity-impl.dylib", "-o", t / "ppl"], check=True)
            for arm, libraries, env in (("stock", a.backend / "stock", {}), ("share", share, {**models, "MP_SHARE_TRACE": "1"})):
                d = subprocess.run([t / "ppl", "-m", a.model, "-f", t / "text", "-c", "4096", "-b", "4096", "-ub", "2048", "-ngl", "99", "-fa", "on", "--chunks", "4",
                                    "--kl-divergence-base", t / "base", *([] if arm == "stock" else ["--kl-divergence"])], text=True, capture_output=True, env={**os.environ, **env, "DYLD_LIBRARY_PATH": str(libraries)})
                log = d.stdout + d.stderr
                if d.returncode:
                    raise SystemExit(arm + "\n" + log[-2500:])
                res[arm] = dict(shared=log.count("MPTRACE SHARE"), lines=[x.strip() for x in log.splitlines() if re.search(r"(Mean +KLD|99.0% +KLD|Same top p:|Mean ln|Final estimate|^ *\d+ +\S+ ±)", x)])
        return res
    raise SystemExit(__doc__)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step")
    for name in ("backend", "share", "model", "work"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--source", type=Path)
    a = p.parse_args()
    for name in ("backend", "share", "model", "work", "source"):
        if getattr(a, name):
            setattr(a, name, getattr(a, name).resolve())
    a.work.mkdir(parents=True, exist_ok=True)
    out = a.work / f"{a.step}.json"
    if out.exists():
        raise SystemExit("done already: " + out.read_text())
    res = step(a.step, a)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
