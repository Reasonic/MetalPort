"""The worker on our own engine with a real model, on the chip: python t_own.py FOLDER MODEL.gguf DRAFT.gguf [PARTS]

PARTS, all by default: alone follow together stop short
It talks to the worker only by its lines. Every chat has a code word of its own, and every question asks for it. Tokens are compared with the same question
asked alone. Another number of rows in a round may take other kernels, so an answer may turn off somewhere without being wrong: that is printed, and only
a missing or foreign code word is an error.
"""
import json
import os
import subprocess
import sys
import time

WORDS = "heron falcon plover osprey linnet magpie kestrel curlew".split()
SCENES = ("A man in a grey coat carried two boxes over the bridge while rain fell on the boats.", "The baker opened her window and counted the gulls on the roof across the street.",
          "Three children argued about a map until the ferry horn ended their talk.", "An old clock in the harbour office was nine minutes late, and nobody corrected it.",
          "The fisherman tied a red cloth to the mast and waited for his brother.", "A letter without a name lay on the wet steps of the library all morning.")


def chat(n, sentences, ask="Which code word is on the label of this chat? Say it first. Then describe the text in ten sentences."):
    text = " ".join(f"{i+1}. {SCENES[(i*(n+2) + n) % len(SCENES)]}" for i in range(sentences))
    return [dict(role="user", content=f"The label of this chat says {WORDS[n]}.\n\n{text}\n\n{ask}")]


class Worker:
    def __init__(self, folder, model, draft, context=18432):
        began = time.time()
        self.p = subprocess.Popen([f"{folder}/metalport-engine", model, str(context), "15", "dflash2"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env={**os.environ, "MP_DRAFT_MODEL": draft})
        self.info = json.loads(self.p.stdout.readline())
        print(f"ready after {time.time() - began:.1f} s: {self.info}", flush=True)
        assert self.info.get("protocol") == 2

    def put(self, **line):
        self.p.stdin.write(json.dumps(line).encode() + b"\n")
        self.p.stdin.flush()

    def start(self, number, messages, count, **more):
        self.put(**{**dict(id=number, messages=messages, max_tokens=count, stream=True, reasoning="raw", rounded=True, predictor="mtp", chats_mb=4096), **more})
        return time.time()

    def line(self):
        raw = self.p.stdout.readline()
        assert raw, "the worker has ended"
        event = json.loads(raw)
        assert "error" not in event and "invalid" not in event, event
        return event

    def read(self, numbers):
        """Results by number, each with the times of its first and last text."""
        results, first = {}, {}
        while set(results) != set(numbers):
            e = self.line()
            if "bytes" in e:
                first.setdefault(e["request"], time.time())
            else:
                results[e["request"]] = dict(e, first=first.get(e["request"]), end=time.time())
        return results

    def ask(self, messages, count, **more):
        began = self.start(1, messages, count, **more)
        r = self.read([1])[1]
        r["wait"] = (r["first"] or r["end"]) - began
        return r

    def reset(self):
        self.put(reset=True)
        assert self.line() == {"reset": True}


faults = []


def show(name, r, n=None):
    s = r["stats"]
    print(f"{name}: prompt {s['prompt_n']}, kept {s['held_n']}, first word {r.get('wait', s['first_ms']/1000):.2f} s, {s['predicted_n']} tokens, {s['decode_tps'] or 0:.1f} tokens/s, "
          f"{s['predicted_n']/max(1, s['rounds']):.2f} a round, chats {s['chats_n']} in {s['chats_bytes']/2**20:.0f} MiB", flush=True)
    if n is not None:
        said = r["text"].lower()
        if WORDS[n] not in said or any(w in said for i, w in enumerate(WORDS) if i != n):
            faults.append(name)
            print(f"   FAULT, wrong code word: {r['text'][:200]!r}", flush=True)


def same(name, got, want):
    at = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), None)
    print(f"   {name}: " + ("the same tokens as alone" if at is None else f"turns off at token {at} of {len(want)}"), flush=True)


def main(folder, model, draft, *parts):
    parts = parts or "alone follow together stop short".split()
    w = Worker(folder, model, draft)
    size, alone = {0: 12, 1: 40, 2: 40, 3: 150}, {}
    for n, sentences in size.items() if set(parts) & {"alone", "together", "stop", "short"} else ():
        w.reset()
        r = w.ask(chat(n, sentences), 160)
        show(f"alone, {sentences} sentences", r, n)
        alone[n] = r["tokens"]
        print(f"   it says: {r['text'][:300]!r}", flush=True)
        if n == 0:
            w.reset()
            same("asked twice", w.ask(chat(n, sentences), 160)["tokens"], r["tokens"])
    if "follow" in parts:
        w.reset()
        talks = {n: chat(n, 40) for n in (1, 2)}
        for turn in range(3):
            for n, talk in talks.items():
                r = w.ask(talk, 90)
                show(f"chat {n} in turn, question {turn + 1}", r, n)
                if turn and r["stats"]["held_n"] < 500:
                    faults.append("chat left early")
                talk += [dict(role="assistant", content=r["text"]), dict(role="user", content="Say the code word of this chat again, then name two things from the text.")]
    if "together" in parts:
        for group in ((1, 2), (0, 1, 2), (0, 1, 2, 3)):
            w.reset()
            began = time.time()
            for n in group:
                w.start(n, chat(n, size[n]), 160)
            results = w.read(group)
            total = sum(len(r["tokens"]) for r in results.values())
            print(f"{len(group)} at once: {total} tokens in {time.time() - began:.1f} s, writing together {total/(max(r['end'] for r in results.values()) - min(r['first'] for r in results.values())):.1f} tokens/s")
            for n in group:
                show(f"   chat {n}", results[n], n)
                same(f"chat {n}", results[n]["tokens"], alone[n])
    if "stop" in parts:
        for wait, n in ((0.3, 3), (1.5, 3), (None, 1)):
            w.reset()
            w.ask(chat(0, 12), 20)
            w.start(7, chat(n, size[n]), 160)
            seen = []
            if wait is None:
                seen = [w.line()["id"] for _ in range(25)]
            else:
                time.sleep(wait)
            began = time.time()
            w.put(cancel=7)
            while "bytes" in (e := w.line()):
                seen.append(e["id"])
            print(f"stopped {'after 25 tokens' if wait is None else f'{wait} s into reading'}: {e['finish_reason']}, answered after {1000*(time.time() - began):.0f} ms, {len(seen)} tokens out")
            if e["finish_reason"] != "cancelled" or e["tokens"] != seen:
                faults.append("stop")
            r = w.ask(chat(n, size[n]), 160)
            show("   the whole question again", r, n)
            same("again", r["tokens"], alone[n])
            r = w.ask(chat(0, 12), 160)
            show("   the chat before it", r, 0)
            same("before", r["tokens"], alone[0])
    if "short" in parts:
        for what, sentences, count, wait in (("a long answer", 12, 600, 2.0), ("a long prompt", 400, 60, 1.0)):
            w.reset()
            w.start(6, chat(6, sentences, "Say the code word of this chat. Then tell a long story about the text."), count)
            time.sleep(wait)
            began = w.start(5, chat(5, 2, "Say only the code word of this chat."), 20)
            r = w.read([5, 6])
            r[5]["wait"] = r[5]["first"] - began
            show(f"a short question beside {what}", r[5], 5)
            show("   the long one", r[6], 6)
    w.p.stdin.close()
    print(f"ended with {w.p.wait(30)}; faults: {faults or 'none'}")
    return bool(faults)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
