"""How many steps a way of drafting needs for the same texts, how fast it is, and whether the answers stay the same.

python -m validation.gguf.t_draft_steps --model TARGET.gguf --draft DFLASH2.gguf --backend NEW [--backend OLD] [--texts held] [--rounds 3] WAY [WAY ...]

A WAY is a word, then options of Engine and switches of the worker, with commas between them: dflash2, dflash2,depth=3, dflash2,depth=7,MP_DRAFT_FIXED=1,
mtp, direct. Every way runs in every backend. The order turns around after each round, because a warm Mac gets slower. It uses the GPU and loads one
model at a time. Texts: main are the three of compare_engines, tune were used to choose the depth rule and what Qwen4 hands to the draft, held were not. asian
needs other parts of the vocabulary, and mixed changes the language in the middle.
Same answer means the same tokens as the first way in the first backend. Fast mode rounds a check of several rows differently, so it can differ there.
"""
import argparse
import hashlib
import os
from pathlib import Path
import statistics
import time

from metalport import Engine
from metalport.gguf import engine as native
from . import compare_engines as ce

TEXTS = {
    "main": [(name[5:], text) for name, text, _ in ce.questions([3200], 0) if name.startswith("many-")],
    "tune": [("sql", "Write a PostgreSQL schema for a library with members, books, copies, loans and fines, then ten useful queries."),
             ("explain", "Explain step by step how a refrigerator moves heat, for a curious fourteen year old."),
             ("table", "Make a Markdown table of the eight planets with diameter, day length, year length, moons and one odd fact each."),
             ("maths", "A train leaves at 14:05 at 80 km/h, another at 14:35 from the same station at 110 km/h. When and where does the second catch the first? Show all steps, then check the result."),
             ("german", "Schreibe einen freundlichen Brief an die Nachbarn wegen eines Sommerfestes im Hof, mit Programm und Bitte um Mithilfe.")],
    "held": [("shell", "Write a Bash script that backs up a folder to a dated archive, keeps the last seven and logs errors. Explain each part."),
             ("essay", "Discuss whether small towns should close their centres to cars. Give both sides and a conclusion."),
             ("recipe", "Give me a full recipe for lentil soup for six people with shopping list, timing and three variations."),
             ("html", "Write a single HTML page with a responsive photo gallery and a dark mode switch, no libraries."),
             ("email", "Write a polite but firm email to a landlord about a heating that has been broken for two weeks.")],
    "asian": [("thai", "ช่วยเขียนสูตรต้มยำกุ้งสำหรับสี่คน บอกวัตถุดิบ ขั้นตอนทีละข้อ และเคล็ดลับให้น้ำซุปหอม"),
              ("japanese", "京都で二日間過ごす旅行の計画を立ててください。時間、交通手段、食事のおすすめも書いてください。"),
              ("chinese", "请写一篇关于城市公共图书馆作用的短文，并给出三条改进建议。")],
    "mixed": [("en-th-en", "Write three paragraphs about the night markets of Bangkok, about 80 words each: the first in English, the second in Thai, the third in English again. Only the three paragraphs."),
              ("th-code", "Write a Python function that validates a Thai national ID number, with a docstring and all comments in Thai. After the code, explain the checksum in English in one paragraph."),
              ("en-ja-en", "Give a short dialogue lesson: an English introduction of 60 words, then ten lines of dialogue in Japanese at a train station, then an English explanation of 60 words.")],
}


PARTS = ("draft", "target", "select", "rollback", "replay")      # of a step, as the engine clocks them on the processor. replay: taking over the features
INSIDE = ("feed", "start", "wait")          # of the draft: giving it the features, starting its pass, waiting for the GPU


def settings(way, draft):
    """Options of Engine and switches of the worker for one way."""
    kind, *rest = way.split(",")
    pairs = [x.split("=", 1) for x in rest]
    if kind not in ("dflash2", "mtp", "direct") or any(len(p) != 2 for p in pairs) or (kind == "dflash2" and not draft):
        raise ValueError("Unknown way " + way)
    options = {"dflash2": dict(plugin="dflash2", predictor="draft", draft_model=draft), "mtp": dict(plugin="qwen4-mtp", predictor="mtp", replay=True), "direct": {}}[kind]
    return {**options, **{k: int(v) for k, v in pairs if k.islower()}}, {k: v for k, v in pairs if not k.islower()}


def visit(args, backend, way, texts):
    """One worker. For each text: steps, tokens after the first, milliseconds, and a mark of the tokens."""
    options, switches = settings(way, args.draft)
    before = {k: os.environ.get(k) for k in switches}
    native.SWITCHES += tuple(k for k in switches if k not in native.SWITCHES)
    os.environ.update(switches)
    try:
        with Engine(args.model, backend=backend, context=args.context, mode=args.mode, **options) as engine:
            print(f"{backend.name} {way}: GPU memory in GB {engine.capabilities.get('gpu_memory')}", flush=True)
            engine.generate("Hello", max_tokens=16)
            rows, parts = [], {}
            for name, text in texts:
                engine.generate(text, max_tokens=args.count)
                r = engine.last_result
                d = r["stats"].get("draft") or {}
                if "few_words" in d:
                    where = [x - r["stats"]["prompt_n"] for x in d.get("word_turns", [])]
                    print(f"      {name}: {d['few_words']} passes with the first part of the vocabulary, changes at token {where}")
                rows.append((sum(r["stats"]["widths"].values()), len(r["tokens"]) - 1, r["stats"]["decode_ms"], hashlib.sha256(str(r["tokens"]).encode()).hexdigest()[:8]))
                for k in PARTS:
                    parts[k] = parts.get(k, 0) + r["stats"].get(k + "_ms", 0)
                for k in INSIDE:
                    parts["draft " + k] = parts.get("draft " + k, 0) + (r["stats"].get("draft") or {}).get(k + "_ms", 0)
            return rows, (r["stats"].get("draft") or {}).get("costs_ms"), parts
    finally:
        for k, v in before.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ways", nargs="+")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--draft", type=Path)
    p.add_argument("--backend", type=Path, action="append", required=True)
    p.add_argument("--texts", nargs="+", choices=TEXTS, default=["main", "held"])
    p.add_argument("--mode", choices=("exact", "fast"), default="fast")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--context", type=int, default=16384)
    p.add_argument("--rest", type=float, default=0, help="seconds to wait before every way but the first, so that a small Mac cools down")
    a = p.parse_args(argv)
    texts = [t for name in a.texts for t in TEXTS[name]]
    for way in a.ways:
        settings(way, a.draft)
    plan, seen = [(b, w) for w in a.ways for b in a.backend], {}
    for turn in range(a.rounds):
        for key in plan[::-1] if turn % 2 else plan:
            if seen:
                time.sleep(a.rest)
            rows, costs, parts = visit(a, *key, texts)
            seen.setdefault(key, []).append(rows)
            steps, made, ms = (sum(r[i] for r in rows) for i in range(3))
            print(f"round {turn + 1} {key[0].name} {key[1]}: {steps} steps, {made / steps:.2f} tokens per step, {1000 * made / ms:.1f} tokens/s", "" if not costs else "costs " + " ".join(f"{c:.1f}" for c in costs), flush=True)
            print("   ms per step:", ", ".join(f"{k} {v / steps:.2f}" for k, v in parts.items()), f"of {ms / steps:.2f}")
    first = [r[3] for r in seen[plan[0]][0]]
    print("\nMedian tokens/s and steps of each text")
    for (backend, way), runs in seen.items():
        cells = [f"{name} {statistics.median(1000 * r[i][1] / r[i][2] for r in runs):.0f} ({'/'.join(str(s) for s in sorted({r[i][0] for r in runs}))})" for i, (name, _) in enumerate(texts)]
        whole = statistics.median(1000 * sum(x[1] for x in r) / sum(x[2] for x in r) for r in runs)
        same = [sum(x[3] == y for x, y in zip(r, first)) for r in runs]
        other = {name: "/".join(r[i][3][:4] for r in runs) for i, (name, _) in enumerate(texts) if any(r[i][3] != first[i] for r in runs)}
        print(f"{backend.name} {way}: {whole:.1f} | {', '.join(cells)} | same answers {'/'.join(map(str, same))} of {len(texts)}", "" if not other else f"| others {other}, first {[y[:4] for (n, _), y in zip(texts, first) if n in other]}")


if __name__ == "__main__":
    main()
