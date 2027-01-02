"""Muse with a Neural Engine that fails: fault_own.py WORKER MODEL DRAFT MODELS
CORE_FAULT=product lets the first product of each long piece fail. The engine then gives the piece up, says so once, and the graphics chip reads alone. The worker has to read that piece again.
Right is what a worker without the Neural Engine's models answers, word for word. Three questions: two long ones of about 1,100 and 1,900 tokens, and one that goes on from the first."""
import json, os, subprocess, sys, tempfile, time
worker, model, draft, models = sys.argv[1:5]
FILL = "The office by the harbour keeps a list of boats, their owners and the days on which they left. Nobody has checked it for years, and some names are crossed out twice. "
def text(n, ask): return f"Case {n}. " + "".join(f"{i+1}. {FILL}" for i in range(n)) + ask
bad = []
def run(what, **more):
    log = tempfile.TemporaryFile()
    env = {**os.environ, "MP_NOTE_STEPS": "1", "MP_DRAFT_MODEL": draft, "MP_ALIVE_MS": "2000", **more}
    p = subprocess.Popen([worker + "/metalport-engine", model, "8192", "15", "dflash2"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env)
    first = json.loads(p.stdout.readline())
    if "MP_MODELS" in more: time.sleep(45)          # they load behind the start, which takes up to half a minute
    def ask(n, messages):
        p.stdin.write(json.dumps(dict(id=n, messages=messages, max_tokens=60, predictor="mtp", rounded=True, reasoning="auto", chats_mb=1024, stream=True, how=True)).encode() + b"\n"); p.stdin.flush()
        ids = []
        while "stats" not in (e := json.loads(p.stdout.readline() or b'{"error": "it ended"}')):
            if "error" in e or "invalid" in e: print(f"{what}: {e}"); bad.append(what); sys.exit(1)
            if "bytes" in e: ids.append(e.get("id"))
        s = e["stats"]; print(f"{what}, question {n}: {s['prompt_n']} tokens, {s['held_n']} known, first token after {s['first_ms']:.0f} ms, pieces given up: {s['breaks']}, read in {[len(x) for _, x in e['how']]}", flush=True)
        return e
    a = [dict(role="user", content=text(26, "Write a letter to the owner of a boat that never came back."))]
    one = ask(1, a); two = ask(2, [dict(role="user", content=text(45, "Explain in detail how a harbour is built."))])
    three = ask(3, a + [dict(role="assistant", **one["message"]), dict(role="user", content=text(30, "And what is the most important point?"))])
    p.stdin.close(); code = p.wait(30); log.seek(0); said = log.read().decode("utf-8", "replace")
    if code: bad.append(what); print(f"{what}: exit code {code}")
    print(f"{what}, its messages: {said.strip() or 'none'}", flush=True)
    return [e["tokens"] for e in (one, two, three)], said, [e["stats"]["breaks"] for e in (one, two, three)]
right, said, _ = run("without the models")
if "failed twice" in said: bad.append("line without models")
got, said, breaks = run("with a failing Neural Engine", MP_MODELS=models, CORE_FAULT="product")
if said.count("the Neural Engine failed twice at") != 1: bad.append("the line"); print("WRONG: the line came", said.count("the Neural Engine failed twice at"), "times instead of once")
if not sum(breaks): bad.append("no fault"); print("WRONG: no piece was given up, so this run proves nothing")
for n, (a, b) in enumerate(zip(right, got), 1):
    if a != b: bad.append(n); print(f"WRONG: answer {n} differs from token {next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))} on")
print("NOT RIGHT" if bad else "ALL RIGHT"); sys.exit(bool(bad))
