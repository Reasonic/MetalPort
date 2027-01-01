"""The questions of t_muse_questions for Qwen4: does the rounding of its prompts on the Neural Engine cost right answers?

Rounding a single product of stock llama.cpp to 16-bit floats changes 3% of Qwen4's most likely tokens on documents, so the share of equal tokens
cannot tell harmless rounding from harmful. Answers can. The plan is fixed before any measurement:
  pilot   as for Muse: 8 texts, stock only, picks the level of each kind of question
  main    TEXTS other texts, 3 questions for each kind, stock against
            ne     fast mode with MP_READ_NE=1
            cpu    stock with its first two layers on the processor (40 of 42 on the GPU, the draft head and the output count), for comparison: a change that llama.cpp itself makes
  pass    ne loses less than 3 points of right answers with 95% confidence (one-sided, texts as the unit), for at least 600 questions
A text is read once. Each question starts at its end, so the text is rounded, and the question (under 256 tokens) stays on the GPU.

  python -m validation.gguf.t_qwen4_questions STEP --model GGUF --source LLAMA_CPP --stock FOLDER --fast FOLDER --out FOLDER [--minutes 4]
STEP is pilot, stock, ne, cpu, compare or check. Every block of texts is kept, and a step ends early at --minutes: call it again to go on.
check compares going back to the saved state with reading everything again, on one text.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from . import t_muse_questions as muse

TEXTS, ASKS, BLOCK = 60, 3, 5


def compile_tool(source, stock, out):
    tool = out / "questions"
    if not tool.exists():
        subprocess.run(["clang++", "-std=c++17", "-O2", "-I", source / "include", "-I", source / "ggml/include", Path(__file__).with_name("t_muse_questions.cpp"),
                        "-L", stock, "-lllama", "-lggml", "-lggml-base", "-o", tool], check=True)
    return tool


def setting(arm, stock, fast):
    """Environment and GPU layers of an arm."""
    if arm == "ne":
        return {"DYLD_LIBRARY_PATH": str(fast), "MP_SHARE": str(Path(fast) / "share"), "MP_M2_UNIT": "1", "MP_READ_NE": "1", "MP_SHARE_TRACE": "1"}, 99
    return {"DYLD_LIBRARY_PATH": str(stock)}, 40 if arm == "cpu" else 99


def ask(a, arm, cases, how="restored"):
    env, layers = setting(arm, a.stock, a.fast)
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("MP_", "DYLD_"))}
    with tempfile.TemporaryDirectory() as t:
        muse.write(cases, Path(t) / "cases")
        d = subprocess.run([compile_tool(a.source, a.stock, a.out), a.model, Path(t) / "cases", how, str(layers)], text=True, capture_output=True, env={**clean, **env})
    if d.returncode:
        raise SystemExit(d.stdout[-500:] + d.stderr[-2000:])
    used = d.stderr.count("MPTRACE READ") - d.stderr.count(" CPU ")
    if (used > 0) != (arm == "ne"):
        raise SystemExit(f"{arm}: {used} products ran on the Neural Engine\n" + d.stderr[-1000:])
    return muse.read(d.stdout.splitlines(), cases)


def answers(a, arm, seed, levels, asks, count):
    """All answers of an arm, or None if the time ran out before."""
    rows, folder = [], a.out / "answers"
    folder.mkdir(exist_ok=True)
    for first in range(0, count, BLOCK):
        file = folder / f"{seed}-{arm}-{first}.json"
        if file.exists():
            saved = json.loads(file.read_text())
            if saved["levels"] != levels or saved["asks"] != asks:
                raise SystemExit(f"{file} belongs to other questions")
        else:
            if time.time() > a.end:
                return None
            saved = dict(levels=levels, asks=asks, rows=ask(a, arm, [muse.case(seed, i, levels, asks) for i in range(first, min(first + BLOCK, count))]))
            part = file.with_suffix(".part")
            part.write_text(json.dumps(saved))
            part.rename(file)
        rows += saved["rows"]
        print(f"{arm} {seed}: {len(rows)} answers, {sum(r['right'] for r in rows)} right", flush=True)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("check", "pilot", "stock", "ne", "cpu", "compare"))
    for name in ("model", "source", "stock", "fast", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--minutes", type=float, default=4)
    a = p.parse_args(argv)
    a.end = time.time() + 60*a.minutes
    a.out.mkdir(parents=True, exist_ok=True)
    every = {k: [1, 2, 3] for k in muse.KINDS}
    if a.step == "check":
        cases = [muse.case("check", 0, {k: [1] for k in muse.KINDS}, 1)]
        cases[0]["questions"].append(cases[0]["questions"][0])         # the first one, which needs no going back, once more after going back
        got = [ask(a, "stock", cases, how) for how in ("restored", "alone")]
        print("after going back the first question has", "the same scores" if got[0][0]["digest"] == got[0][-1]["digest"] else "OTHER SCORES")
        print("largest change of an answer's log probability", max(abs(x["logprob"] - y["logprob"]) for x, y in zip(*got)))
        print(f"the same scores for {sum(x['digest'] == y['digest'] for x, y in zip(*got))} of {len(got[0])} answers, the same judgement for {sum(x['right'] == y['right'] for x, y in zip(*got))}")
        return
    pilot = answers(a, "stock", "qwen4-pilot", every, 2, muse.PILOT)
    if pilot is None:
        return print("not finished: call it again")
    levels, shares = muse.choose(pilot)
    if len(levels)*ASKS*TEXTS < 600:
        raise SystemExit(f"only {len(levels)} kinds are left, too few questions: {shares}")
    if a.step == "pilot":
        return print(json.dumps(dict(levels=levels, shares=shares)))
    got = {arm: answers(a, arm, "qwen4-main", levels, ASKS, TEXTS) for arm in (("stock", "ne", "cpu") if a.step == "compare" else (a.step,))}
    if any(v is None for v in got.values()):
        return print("not finished: call it again")
    if a.step == "compare":
        for arm in ("ne", "cpu"):
            print(arm, json.dumps(muse.compare(got["stock"], got[arm])))


if __name__ == "__main__":
    main()
