"""Build the libraries of build_t_muse and test them on Muse Glimmer, one short step per call.

  python -m validation.gguf.t_muse_steps build --source LLAMA_CPP_b13044 --release OFFICIAL_b13044 --out FOLDER
  python -m validation.gguf.t_muse_steps STEP --source ... --out FOLDER --model MUSE_Q4_K.gguf

build compiles only. Every other step needs a free GPU and, with the model, about 18 GB of free memory:
  check, rate     made-up blocks without the model: errors against FP64, and products per second
  probe           where the time of a large product goes: reading, unpacking, scaling, and the order of the tiles
  tiles           the same with 128, 256 and 512 tokens for each unpacked piece of the weights
  feed            why larger tiles are slow, and weights unpacked once into a small buffer
  ane-check, ane-rate[-ARMS]  the feed-forward products on the Neural Engine, and beside the GPU (arms of t_muse_ane.mm)
  ane-sync        what it costs to pass work between the GPU and the Neural Engine
  flat            check and rate of museFlat beside stock, musePairWalk and museWideWalk
  spikes          flat with a list of the large inputs, limits of 4, 6 and 8 rms, on the inputs in OUT/inputs.bin
  shapes          every output bit of build_t_muse_prompt against stock, on shapes of Muse and Qwen3.5 without a model
  lean, lean2     museLean beside museWideWalk and flat on the inputs in OUT/inputs.bin; lean2 is the second version
  place           the same kernels as inside a model: weights in a mapped file, other weights each time, two at once
  few             products of 4 to 16 rows: stock's tiles against the new matrix-unit kernels of build_t_muse_few; few8 after INT8 was added,
                  few4 with the kernel that reads the packed codes, fewHalf with inputs as half,
                  fewParts what the row-scale kernel waits for: reading, unpacking or the matrix unit
  rows-ARMS       the whole model checking 1 to 16 tokens: time and score digest, stock first
  walk-check, long-check, walk-rate   check and rate under a new name, for the kernels added after the first run
  attn-check, attn-rate       the same for the attention kernel
  trace-SIZE[-ARM]            where the time of a whole prompt goes: GPU time against wall time, then every kind of operation
  inputs          writes the inputs of the large products for one docs and one code prompt to OUT/inputs.bin, for t_muse_flat
  same-CONTEXT[-ARMS]         score digests of 17 tokens after prompts of 1, 33, 500 and up to 4,101 tokens, compared with
                  stock. 545 and 2560 are contexts at which the older exact build differed.
  count[-ARMS]    how many products or attentions of a 2,048-token prompt take the new path. Expected for the products:
                  411, eight for each of 51 layers and q, k, v of the last layer, where only the output rows go further.
                  Expected for the attention: 52. "kept" counts products that found their inputs ready (museApartOnce).
  kl-docs-ARM, kl-code-ARM    KL divergence to stock over 4 chunks of 4,096 tokens
  klfew-docs-ARMS, klfew-code-ARMS   the same over 2 chunks, read 16 rows at a time as in a check of drafts
  questions-pilot, questions-same, questions-main-ARMS   short questions about long texts, see t_muse_questions
  speed-SIZE-N[-ARMS]         prompt and decode speed, SIZE is 2K, 8K, 16K or 32K. N rotates the order of the arms.
ARMS are names joined by +, for example stock+museWide. Arms that end in Attn run with MP_ATTN_SHARE=1.
A finished step writes OUT/STEP.json and is never repeated.
"""
import argparse
from argparse import Namespace
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile
import time

ARMS = ("stock", "museExact", "museWalk", "musePair", "musePairWalk", "museWide", "museWideWalk", "musePairWalkAlone", "museFlat4", "museFlat6", "museFlat8", "museFlat1", "museLong", "museFew", "museFew3", "museFewRow", "museFewCode", "museFewHalf")
SHARED = ("museAttn", "museWideAttn")
SIZES = {"2K": 2048, "8K": 8192, "16K": 16384, "32K": 32768}
TEXTS = {"docs": ("docs", ("speculative.md", "function-calling.md", "build.md")), "code": ("src", ("llama-sampler.cpp", "llama-grammar.cpp"))}


def build(source, release, out):
    import shutil

    from metalport.gguf import build_moe, engine
    from . import build_t_decode_release as release_build
    from . import build_t_muse as muse, build_t_muse_attention as attention, build_t_muse_checks as checks, build_t_muse_few as few, build_t_muse_flat as flat, build_t_muse_prompt as long_prompt

    out.mkdir(parents=True, exist_ok=True)
    modes = [*ARMS[1:], "museWideAudit", "museFlat4Audit", *SHARED, "museAttnAudit"]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        patch = lambda raw, mode: dict(raw) if mode == "stock" else (attention if "Attn" in mode else flat if "Flat" in mode else checks if "FewHalf" in mode else few if "Few" in mode else long_prompt if mode == "museLong" else muse).patch_sources(raw, mode)
        build_moe.build(Namespace(source=source, release=release, out=tmp / "metal"), ["stock", *modes], muse.HASHES, patch)
        for mode in ["stock", *modes]:
            base = tmp / mode
            base.mkdir()
            shutil.move(tmp / "metal" / mode, base / "packed")
            engine.build_engine(source, base)
            release_build.build_worker(source, base, out / mode)
            print("built", mode, flush=True)


def tokens(count, seed=5):
    """The cost of a dense model does not depend on the text, so made-up ids are enough for speed and equality."""
    pick = random.Random(seed)
    return [pick.randrange(1000, 200000) for _ in range(count)]


@contextmanager
def load(out, arm, model, context):
    from metalport.gguf.engine import Engine

    class Switched(Engine):
        """The engine drops MP_ variables of the caller, so the test switch is set here."""
        def _prepare(self, *args):
            root, env, verify = super()._prepare(*args)
            return root, dict(env, MP_ATTN_SHARE="1") if "Attn" in arm else env, verify

    with Switched(model, backend=out / arm, context=context) as engine:
        yield engine


def show(r):
    return {k: round(r["stats"][k], 2) for k in ("prompt_n", "prompt_ms", "prompt_tps", "predicted_n", "decode_tps", "wall_ms", "peak_rss_bytes")}


def kl(source, out, model, text, arms, chunks=4, rows=2048):
    """Stock reads the text as a prompt. The arms read it in pieces of so many rows, so 16 tests the products of a check."""
    folder, files = TEXTS[text]
    res = {}
    with tempfile.TemporaryDirectory(dir=out) as t:
        t = Path(t)
        (t / "text").write_text("\n\n".join((source / folder / f).read_text() for f in files))
        (t / "main.cpp").write_text("int llama_perplexity(int, char **); int main(int c, char ** v) { return llama_perplexity(c, v); }")
        subprocess.run(["clang++", t / "main.cpp", out / "stock/packed/libllama-perplexity-impl.dylib", "-o", t / "ppl"], check=True)
        subprocess.run(["clang++", "-std=c++17", "-dynamiclib", "-I", source / "include", "-I", source / "ggml/include", Path(__file__).with_name("t_compact_place.cpp"),
                        out / "stock/packed/libllama.dylib", "-o", t / "place.dylib"], check=True)
        for name, extra in (("stock", []), *((arm, ["--kl-divergence"]) for arm in arms)):
            start = time.time()
            d = subprocess.run([t / "ppl", "-m", model, "-f", t / "text", "-c", "4096", "-b", "4096", "-ub", str(rows if extra else 2048), "-ngl", "99", "-fa", "on",
                                "--chunks", str(chunks), "--kl-divergence-base", t / "base", *extra], text=True, capture_output=True,
                               env=dict(os.environ, DYLD_LIBRARY_PATH=str(out / name / "packed"), DYLD_INSERT_LIBRARIES=str(t / "place.dylib"), MP_ATTN_SHARE="1" if "Attn" in name else "0"))
            log = d.stdout + d.stderr
            if d.returncode:
                raise SystemExit(name + "\n" + log[-2500:])
            res[name] = dict(seconds=round(time.time() - start), lines=[x.strip() for x in log.splitlines()
                             if re.search(r"(MP_COMPACT|Mean +KLD|99.0% +KLD|Same top p:|Mean ln|Final estimate|^ *\d+ +\S+ ±)", x)])
    return res


def run_tool(file, source, out, arm, *args):
    """Compile a small program against the library of one arm and return what it prints."""
    file = Path(__file__).with_name(file)
    tool, libraries = out / "kernels" / file.stem, out / arm / "packed"
    tool.parent.mkdir(exist_ok=True)
    tool.unlink(missing_ok=True)
    subprocess.run(["clang++", "-std=c++17", "-O2", *(["-fobjc-arc", "-framework", "Foundation", "-framework", "Metal"] if file.suffix == ".mm" else []),
                    "-I", source / "include", "-I", source / "ggml/include", file, "-L", libraries, "-lllama", "-lggml", "-lggml-base", "-Wl,-rpath," + str(libraries), "-o", tool], check=True)
    d = subprocess.run([tool, *map(str, args)], text=True, capture_output=True, env=dict(os.environ, MP_ATTN_SHARE="1" if "Attn" in arm else "0"))
    if d.returncode:
        raise SystemExit(d.stdout + d.stderr)
    return d.stdout.splitlines()


def step(name, source, out, model):
    if name in ("check", "rate", "flat", "place", "shapes", "spikes", "lean", "lean2", "walk-check", "long-check", "walk-rate", "probe", "tiles", "feed", "attn-check", "attn-rate"):
        from . import t_muse_attention, t_muse_feed, t_muse_kernel, t_muse_probe
        tool = t_muse_attention if name.startswith("attn-") else t_muse_probe if name in ("probe", "tiles") else t_muse_feed if name == "feed" else t_muse_kernel
        d = tool.main(source / "ggml/src/ggml-metal", out / "kernels" / tool.__name__.rsplit("_", 1)[1], "rate" if name in ("probe", "feed") else "lean" if name == "lean2" else name.split("-")[-1], *([out / "inputs.bin"] if name in ("spikes", "lean", "lean2") else []))
        if d.returncode:
            raise SystemExit(d.stdout + d.stderr)
        return d.stdout.splitlines()
    what, *rest = name.split("-")
    if what == "rows":          # time and score digest of one check of 1 to 16 rows
        return {arm: run_tool("t_muse_rows_engine.cpp", source, out, arm, model, "1,2,3,4,8,9,12,16", 7) for arm in ("stock", *rest[0].split("+"))}
    if what == "trace":
        return run_tool("t_muse_trace.mm", source, out, rest[1] if len(rest) > 1 else "stock", model, SIZES[rest[0]])
    if what in ("few", "few8", "few4", "fewHalf", "fewParts"):        # a finished step is not repeated, so the INT8 kernels have a name of their own
        from .build_t_muse_few import write
        folder = out / "kernels/few"
        write(source / "ggml/src/ggml-metal", folder)
        subprocess.run(["clang++", "-std=c++17", "-O2", "-fobjc-arc", Path(__file__).with_name("t_muse_rows.mm"), "-framework", "Foundation", "-framework", "Metal", "-o", folder / "rows"], check=True)
        lines = []
        for shape in (("6656", "19968"), ("19968", "6656"), ("6656", "4096"), ("6656", "202048")):
            d = subprocess.run([folder / "rows", folder / "few.metal", "q4_K", *shape, *(("16", "int8_row") if what == "fewParts" else ("8,16", "half", "int4", "int8_row_q4") if what == "fewHalf" else ("4,8,9,16",))], text=True, capture_output=True)
            if d.returncode:
                raise SystemExit(d.stdout + d.stderr)
            lines += d.stdout.splitlines()
        return lines
    if what == "inputs":
        return run_tool("t_muse_inputs.cpp", source, out, "stock", model, out / "inputs.bin", source / "docs/function-calling.md", source / "src/llama-grammar.cpp")
    if what == "ane":
        from . import t_muse_ane as ane
        d = ane.main(out / "kernels/ane", rest[0], rest[1].replace("+", ",") if len(rest) > 1 else "byte4,half4,ffn4", source / "ggml/src/ggml-metal")
        if d.returncode:
            raise SystemExit(d.stdout + d.stderr)
        return d.stdout.splitlines()
    if what == "questions":
        from . import t_muse_questions
        return t_muse_questions.step("-".join(rest), source, out, model)
    if what == "kl":
        return kl(source, out, model, rest[0], rest[1].split("+"))
    if what == "klfew":
        return kl(source, out, model, rest[0], rest[1].split("+"), chunks=2, rows=16)
    fixed = {"same": 1, "count": 0, "speed": 2}[what]
    arms = rest[fixed].split("+") if len(rest) > fixed else {"same": ARMS[:5], "count": ("museWide", "museAttn"), "speed": ARMS}[what]
    res = {}
    if what == "same":
        context = int(rest[0])
        for arm in dict.fromkeys(("stock", *arms)):
            with load(out, arm, model, context) as e:
                res[arm] = {n: e.generate_ids(tokens(n), max_tokens=17, stop_eos=False, audit=True)["scores_sha256"]
                            for n in (1, 33, 500, 2048, 4101) if n + 17 < context}
        res["equal"] = {arm: res[arm] == res["stock"] for arm in arms if arm != "stock"}
        return res
    if what == "count":
        for arm in arms:
            with load(out, arm + "Audit", model, 4608) as e:
                r = e.generate_ids(tokens(2048), max_tokens=4, stop_eos=False)
                e._log.seek(0)
                log = e._log.read().decode(errors="replace")
            res[arm] = dict(products=len(re.findall("MPTRACE MUSE", log)), kept=len(re.findall("MPTRACE MUSE.* kept", log)), attentions=len(re.findall("MPTRACE SHARE", log)), **show(r))
        return res
    count, arms = SIZES[rest[0]], list(arms)
    turn = int(rest[1]) % len(arms)
    for arm in arms[turn:] + arms[:turn]:
        with load(out, arm, model, count + 512) as e:
            e.generate_ids(tokens(1024, 6), max_tokens=8, stop_eos=False)        # warm up
            # The same request three times, because a build may slow down only repeated requests.
            runs = [show(e.generate_ids(tokens(count), max_tokens=64, stop_eos=False)) for _ in range(3)]
            res[arm] = dict(sorted(runs, key=lambda r: r["wall_ms"])[1], slowest_wall_ms=max(r["wall_ms"] for r in runs), runs=runs)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--release", type=Path)
    p.add_argument("--model", type=Path)
    a = p.parse_args()
    source, out = a.source.resolve(), a.out.resolve()
    if a.step == "build":
        return build(source, a.release.resolve(), out)
    done = out / (a.step + ".json")
    if done.exists():
        return print(done.read_text())
    res = step(a.step, source, out, a.model)
    part = done.with_suffix(".tmp")
    part.write_text(json.dumps(res, indent=1))
    part.replace(done)
    print(done.read_text())


if __name__ == "__main__":
    main()
