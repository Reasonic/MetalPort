"""Several chats with the real engine, stopped at random moments: cancel_own.py WORKER MODEL DRAFT MODELS|- SECONDS [SEED]
Fails (exit 1) on: a worker that ends, a wrong answer, 20 s without any line while requests wait, a request older than 60 s, memory that stays taken, or if too few stops came in one of the three places.
The rule for answers, fixed before the first run: each request is first asked alone, once with an empty memory and once behind the chat it belongs to. Its tokens under load have to be those of one of the
two, up to where it was stopped. If both already differ that is printed.
Five of twelve requests are stopped on purpose: two behind their 1st to 12th text, three 0.3 to 3 s after a long question was asked, which is while it is read (two until 16:41 on 2027-01-01, which gave only 3 such stops in some runs).
A request older than 60 s is a fault, and the run goes on. Only reported is a whole answer to more than 1,000 tokens that took long: until 16:45 on 2027-01-01 that was a limit as well. It was missed in four runs on the
M4 Max, and a replay of a real one showed that it lies within chance for this load, so it was replaced afterwards by the 60 s alone (on the M5 see STOP_LATE). It is 1.5 times
its fair share, and 2 times while exactly one other request is there. Beside somebody who writes a prompt is read in small pieces, as nobody may pause for 0.5 s, and those cost about 4.6 ms
a token on the M4 Max instead of 1.6 to 1.8 (measured 2027-01-01). The fair share is the time alone times the requests that are there at each moment. And so is a pause of more than 0.5 s in a text. STOP_PAUSE: another limit for it. 1.2 s for own-q5 only, set on
2027-01-01 before its first stop run: one call of its engine takes up to 1.15 s without coming back (measured in core-switch-cancel-q5-long). Pauses over 0.5 s are counted and reported. At the end stands a log of the oldest ones and of all late ones: what each needed alone, and when it would have ended with a fair
share of the chip, which is the time alone divided by the number of requests that were there at each moment.
A model whose chats have a state (Qwen4) uses the limit in the worker's chats-mb.txt, and the load begins with six long questions at once, more than fit: each running chat has a state of 189.4 MB (calculated from
the engine's source: 2 places of 94.7 MB), and all but the first one count towards the limit. With 700 MB five requests never fit, whatever their length. The run has to contain such moments, and the answers have to be right."""
import collections, hashlib, json, os, queue, random, subprocess, sys, threading, time
worker, model, draft, models, seconds = sys.argv[1:6]
chance = random.Random(int(sys.argv[6]) if len(sys.argv) > 6 else 1)
COUNT, TOGETHER = 120, 6
PAUSE, pauses = float(os.environ.get("STOP_PAUSE", 0.5)), []
STATE = 189.4e6
try: room = int(open(worker + "/chats-mb.txt").read()); ROOM = -1       # the worker's own limit holds
except FileNotFoundError: room, ROOM = 1074, 1024
FILL = "The office by the harbour keeps a list of boats, their owners and the days on which they left. Nobody has checked it for years, and some names are crossed out twice. "
ASK = ["Write a long text about how tides work.", "Write a Python program that sorts a list of boats by their day, with comments.", "Write a letter to the owner of a boat that never came back.",
       "Explain in detail how a harbour is built.", "Write a story about a child who finds the list."]
SIZES = [0, 6, 22, 45, 80]
def text(n, ask): return f"Case {n}. " + "".join(f"{i+1}. {FILL}" for i in range(SIZES[n])) + ask
bad = []
def wrong(what): bad.append(what); print("WRONG:", what, flush=True)

env = {**os.environ, "MP_NOTE_STEPS": "1", "MP_ALIVE_MS": "5000", **({"MP_TRACE": os.environ["STOP_TRACE"]} if "STOP_TRACE" in os.environ else {}), "MP_DRAFT_MODEL": draft, **({"MP_MODELS": models} if models != "-" else {})}
began = time.monotonic()
p = subprocess.Popen([worker + "/metalport-engine", model, "8192", "15", "dflash2"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
lines = queue.Queue()
def reader():
    for line in p.stdout: lines.put(json.loads(line))
    lines.put(None)
threading.Thread(target=reader, daemon=True).start()
def put(**line): p.stdin.write(json.dumps(line).encode() + b"\n"); p.stdin.flush()
def line(wait=120):
    try: e = lines.get(timeout=wait)
    except queue.Empty: wrong(f"no line for {wait} s"); finish()
    if e is None or "error" in e or "invalid" in e: wrong(f"the worker ended or refused: {e}, exit code {p.poll()}"); finish()
    return line(wait) if "alive" in e and len(e) == 1 else e
def finish():
    if p.poll() is None and not bad:
        p.stdin.close()
        try: code = p.wait(30)
        except subprocess.TimeoutExpired: code = "none, it did not end"
        if code: wrong(f"exit code {code}")
    elif p.poll() is None: p.kill()
    print(f"{'NOT RIGHT' if bad else 'ALL RIGHT'}, {len(bad)} faults, after {time.monotonic()-began:.0f} s", flush=True); os._exit(bool(bad))
def start(number, messages, count=COUNT, **more): put(id=number, messages=messages, max_tokens=count, predictor="mtp", rounded=True, reasoning="auto", chats_mb=ROOM, stream=True, **more)
def alone(messages, count=COUNT, **more):
    start(0, messages, count, **more)
    while "stats" not in (e := line()): pass
    return e
def reset():
    put(reset=True); assert line() == {"reset": True}
def taken():            # bytes of chats and states once all others have gone
    reset(); return alone(SMALL, 8)["stats"]["chats_bytes"]
SMALL = [dict(role="user", content="Name three boats.")]

info = line(); states = "qwen4" in info["architecture"]; print(f"{info['architecture']}, together {info['together']}, continues {info['beginning']}, ready after {time.monotonic()-began:.1f} s", flush=True)
if models != "-": time.sleep(float(os.environ.get("STOP_WAIT", 12)))        # the models for long prompts load behind that
before = taken(); print(f"memory with one small chat: {before/1e6:.0f} MB", flush=True)
parted0 = []
asked, right, need = {}, collections.defaultdict(list), {}         # need: seconds alone with an empty memory, until the first token and to the end
# STOP_ALONE: a file for what was measured alone. The first run of a build makes it (on the M5 that takes 3 of the 5 minutes that a job may take), later ones with the same worker and model read it and have more time
kept = os.environ.get("STOP_ALONE"); build = hashlib.sha256(open(worker + "/metalport-engine", "rb").read()).hexdigest() + " " + model + " " + models
saved = json.load(open(kept)) if kept and os.path.exists(kept) else None
if saved and saved["build"] != build: wrong(f"{kept} is from another worker"); finish()
if saved:
    for n, kind, messages, answers, times in saved["alone"]: asked[n, kind], right[n, kind], need[n, kind] = messages, answers, times
    print(f"what was measured alone comes from {kept}", flush=True)
else:
    for n in range(5):
        first = [dict(role="user", content=text(n, ASK[n]))]
        reset(); e = alone(first); right[n, "first"].append(e["tokens"]); asked[n, "first"] = first
        asked[n, "on"] = first + [dict(role="assistant", **e["message"]), dict(role="user", content="And what is the most important point?")]
        asked[n, "other"] = [dict(role="user", content=text(n, ASK[(n+1) % 5]))]                 # the last question was changed
        for kind in ("on", "other"): right[n, kind].append(alone(asked[n, kind])["tokens"])        # behind the chat
    for key, messages in asked.items():
        for again in range(1 + (key[1] == "first")): 
            if not again: reset()
            e = alone(messages); t = e["tokens"]
            if not again: need[key] = e["stats"]["first_ms"]/1e3, e["stats"]["wall_ms"]/1e3, e["stats"]["predicted_n"]
            if t not in right[key]:
                i = next((i for i, (x, y) in enumerate(zip(t, right[key][0])) if x != y), min(len(t), len(right[key][0])))
                right[key].append(t); print(f"alone {key} has {len(right[key])} answers, another one from token {i} on", flush=True)
    # A short question of another chat comes while a long one is read alone. Its first text may come at most 1 s later than alone
    start(0, SMALL, 20); t = time.monotonic(); first = 0
    while "stats" not in (e := line()): first = first or (time.monotonic() if e.get("parts") or "parts" not in e else 0)
    first, small, late = first - t, e["tokens"], []
    for delay in (0.7, 2, 4):
        reset(); start(1, asked[4, "first"], 30, how=True); time.sleep(delay); start(2, SMALL, 20); t = time.monotonic(); seen, ends = 0, {}
        while len(ends) < 2:
            e = line()
            if e["request"] == 2 and not seen and e.get("parts"): seen = time.monotonic() - t
            if "stats" in e: ends[e["request"]] = e
        late.append((seen - first, ends[1]["stats"]["breaks"], ends[1]["stats"]["first_ms"]/1e3))
        if seen - first > 1: wrong(f"a short question {delay} s behind a long one had its first text {seen - first:.2f} s later than alone")
        if ends[2]["tokens"] != small: wrong(f"the short question {delay} s behind a long one got another answer")
        if not any(ends[1]["tokens"] == a[:30] for a in right[4, "first"]): early = (ends[1]["tokens"], ends[1]["how"]); parted0.append((f"short one after {delay} s", (4, "first"), *early, f"the long question with a short one after {delay} s"))
    print(f"a short question's first text alone {first:.2f} s, and 0.7, 2 and 4 s behind a long one later by " + ", ".join(f"{a:.2f} s (pieces broken off: {b}, the long one's first token after {c:.1f} s)" for a, b, c in late), flush=True)
    if kept and not bad and not parted0:
        with open(kept, "w") as f: json.dump(dict(build=build, alone=[[*k, asked[k], right[k], need[k]] for k in asked]), f)
reset(); print(f"{len(asked)} requests asked alone, after {time.monotonic()-began:.0f} s", flush=True)

live, number, counts, held, looked = {}, 0, collections.Counter(), 0, time.monotonic()
asides, unsent, over60, alive, handled, overdue = [0], 0, [], 0, -1, 0
crowded, crowds, full = 0, 0, False       # seconds with more requests than fit into memory, and how often that began
# How old a request may get. 60 s. Decided for the M5 on 2027-01-01 before its first run with this worker, as 60 s would be less there than 1.5 times a fair share: 60 s with up to three requests at
# once, and with four to six 1.5 times the fair share of the longest one. STOP_LATE: these seconds, calculated beforehand. What was measured above may only make them less
crowd = float(os.environ.get("STOP_LATE", 60))
if crowd > 60: crowd = max(60, min(crowd, 1.5*TOGETHER*max(w for _, w, _ in need.values())))
print(f"a request may be {crowd:.0f} s old with four to six at once, 60 s with up to three. The longest one takes {max(w for _, w, _ in need.values()):.1f} s alone", flush=True)
heard = looked; ended, ticked, parted = [], looked, parted0
end = time.monotonic() + float(seconds)
def log():
    print("number, kind, age, seconds alone (in its time beside the others: the end with a fair share), tokens, known, answer | chip's time for its prompt, first piece after, first token after, last text after, longest time without text, pieces broken off, times it waited for others or for memory (rests), tokens read again, memory of all chats at its end, requests that came after it")
    for i, r, where, s, age in sorted(ended, key=lambda x: -x[4]):
        if age < 30 and not r["late"]: continue
        x = r["texts"]; gap = max((b - a for a, b in zip(x, x[1:])), default=0)
        print(f"{i:3} {r['key']} {where}: {age:5.1f} s, alone {r['need']:.1f} ({format(r['fair'], '.1f') if r['fair'] else 'not reached'}), {s['prompt_n']} tokens, {s['held_n']}, {s['predicted_n']} | {s['prompt_ms']/1e3:.1f}, {s['sent_ms']/1e3:.1f}, {s['first_ms']/1e3:.1f}, {x[-1] - r['began'] if x else 0:.1f}, {gap:.1f}, {s['breaks']}, {s['rests']}, {s['again_n']}, {s['chats_bytes']/1e6:.0f} MB, {len(r['others'])}", flush=True)
    print(f"memory of all chats, at the ends of answers: half below {sorted(s['chats_bytes'] for *_, s, _ in ended)[len(ended)//2]/1e6:.0f} MB, most {max(s['chats_bytes'] for *_, s, _ in ended)/1e6:.0f} MB of {room}{" and the first state" if states else ""}. {sum(s['again_n'] > 0 for *_, s, _ in ended)} requests read tokens again")
    whole = sorted(a for _, _, w, _, a in ended if w == "whole")
    if whole: print(f"{len(whole)} whole answers: half within {whole[len(whole)//2]:.1f} s, 90% within {whole[len(whole)*9//10]:.1f}, longest {whole[-1]:.1f}")
    fair = [(a, r["fair"]) for _, r, w, _, a in ended if w == "whole" and r["fair"]]; slow = [a/f for a, f in fair if f > 1]
    print(f"{len([x for x in slow if x > 1.5])} of {len(slow)} whole answers took more than 1.5 times their fair time, {len([1 for _, r, w, _, a in ended if w == 'whole' and not r['fair']])} ended before it", flush=True)
while True:
    now = time.monotonic()
    for r in live.values(): r["share"] += (now - ticked)/len(live); r["fair"] = r["fair"] or (now - r["began"] if r["share"] >= r["need"] else 0); r["spent"] += (now - ticked)/len(live)/(2 if len(live) == 2 else 1.5); r["due"] = r["due"] or (now - r["began"] if r["spent"] >= r["need"] else 0)
    if states:
        if (len(live) - 1)*STATE > room*1e6: crowded += now - ticked; crowds += not full; full = True
        else: full = False
    ticked = now
    quiet = now > end or now - looked > 30          # nothing new: all have to end, and their memory has to come back
    if quiet and not live:
        looked = time.monotonic(); after = taken(); print(f"memory with one small chat: {after/1e6:.0f} MB, {sum(counts.values())} answers so far", flush=True)
        if after != before: wrong(f"{(after-before)/1e6:.1f} MB stay taken")
        reset(); looked = time.monotonic()
        if now > end: break
        continue
    if not quiet and len(live) < TOGETHER and chance.random() < 0.3:
        number += 1; key = chance.choice(sorted(asked)); count = chance.choice((1, 20, COUNT, COUNT))
        stop = chance.choice((0, chance.uniform(0, 0.05), chance.uniform(0, 0.6), chance.uniform(0, 2.5), None, None))
        aim = random.Random(f"{sys.argv[6:]} {number}"); texts = None
        if number % 6 == 2: stop, texts = None, aim.randint(1, 12); count = COUNT
        if number % 6 == 5 or number % 12 == 9 or number % 12 == 3: stop, count, key = aim.uniform(0.3, 3), COUNT, (aim.choice((3, 4)), aim.choice(("first", "other")))
        if states and number <= 6: count, texts, stop, key = COUNT, None, None if number < 6 else 4, [(3, "first"), (4, "first"), (3, "other"), (4, "other"), (3, "on"), (4, "on")][number-1]        # all at once; the last one is stopped after 4 s
        if not live: heard = now
        start(number, asked[key], count, how=True); live[number] = dict(key=key, count=count, stop=None if stop is None else now + stop, began=now, put=False, stop_at=texts, late=False, share=0, fair=0, spent=0, due=0, texts=[], ids=[], raw=b"", others=[])
        first, whole, made = need[key]; live[number]["need"] = first + (whole - first)*max(0, min(count, made) - 1)/max(1, made - 1)
        for i, r in live.items():
            if i != number: r["others"].append(number)
    for i, r in live.items():
        if r["stop_at"] and not r["put"] and len(r["texts"]) >= r["stop_at"] and now - r["texts"][-1] > 0.12: put(cancel=i); r["put"] = True        # no text for so long: it waits, or somebody's prompt is read
        if r["stop"] is not None and not r["put"] and now >= r["stop"]: put(cancel=i); r["put"] = True
        r["most"] = max(r.get("most", 0), len(live))
        if now - r["began"] > 60 and i not in over60: over60.append(i)
        if now - r["began"] > (crowd if r["most"] > 3 else 60): 
            if not r["late"]: r["late"] = True; wrong(f"request {i} {r['key']} is {now - r["began"]:.0f} s old, {'text since ' + format(r['texts'][0] - r['began'], '.1f') + ' s' if r['texts'] else 'no text yet'}, {len(live)} there, fair end {r['fair'] and round(r['fair'], 1)}")
            if now - r["began"] > 150: wrong(f"request {i} is 150 s old"); log(); finish()
    if live and now - heard > 20:
        wrong("20 s without a line")
        for i, r in live.items(): print(f"  request {i} {r['key']}: {now - r['began']:.1f} s old, {len(r['texts'])} texts, the last {now - r['texts'][-1] if r['texts'] else 0:.1f} s ago, asked for {r['count']} tokens, cancelled: {r['put']}", flush=True)
        for _ in range(2):          # where it stands
            s = subprocess.run(["/usr/bin/sample", str(p.pid), "1", "-mayDie"], capture_output=True, text=True).stdout
            print("\n".join(l[:230] for l in s[s.find("Call graph"):].splitlines()[:70]), flush=True)
        print("\n".join(subprocess.run(["/bin/ps", "-o", "pid,%cpu,time,rss,state", "-p", str(p.pid)], capture_output=True, text=True).stdout.splitlines()), flush=True)
        finish()
    try: e = lines.get(timeout=0.01)
    except queue.Empty: continue
    if e is None or "error" in e or "invalid" in e: wrong(f"the worker ended or refused: {e}, exit code {p.poll()}"); finish()
    if "alive" not in e or len(e) > 1: heard = time.monotonic()
    if "alive" in e and len(e) == 1: alive += 1; heard = heard if e["alive"] == handled else time.monotonic(); handled = e["alive"]; continue       # it works, and nobody has a text just now
    i = e["request"]
    if "stats" not in e: 
        r = live[i]; r["texts"].append(heard)
        r["ids"].append(e.get("id")); r["raw"] += bytes(e["bytes"])
        continue
    r, s, t = live.pop(i), e["stats"], e["tokens"]
    stopped = e["finish_reason"] == "cancelled"
    where = "whole" if not stopped else "stopped in its answer" if t else "stopped while reading" if s["sent_ms"] else "stopped before its first piece"
    ended.append((i, r, where, s, heard - r["began"]))
    counts[where] += 1; held += s["held_n"] > 0
    asides.append(s.get("aside_ms", 0)); unsent += s.get("unsent_n", 0) > 0
    sent = [x for x in r["ids"] if x is not None]
    if t[:len(sent)] != sent or len(t) - len(sent) > 1 or e["text"] != r["raw"].decode("utf-8", "replace"): wrong(f"request {i} {r['key']}, {where}: {len(sent)} tokens were sent and {len(t)} stand in the result, or the texts differ")
    if stopped and not r["put"]: wrong(f"request {i} was cancelled by nobody")
    if not any(t == (a[:len(t)] if stopped else a[:r["count"]]) for a in right[r["key"]]):
        a = right[r["key"]][0]; parted.append((i, r["key"], t, e.get("how"), f"request {i} {r['key']}, {where}: another token at {next((k for k, (x, y) in enumerate(zip(t, a)) if x != y), min(len(t), len(a)))} of {len(t)}, {s['held_n']} known, {s['shared_rounds']} of {s['rounds']} rounds shared"))
# An answer may differ if its prompt was cut elsewhere, as the engine rounds differently then. Read alone in the very same steps, it has to be the same word for word
cuts = 0
for i, key, t, how, what in parted:
    if not how: wrong(what + ", and nobody knows how it was read"); continue
    reset(); x = alone(asked[key], len(t), how=True, repeat=how); same = x["tokens"] == t; cuts += same
    if x["how"] != how: wrong(f"request {i}: the steps were not repeated as they were")
    steps = [(a, len(b)) for a, b in how if len(b) > 16]
    if same: print(f"{what}. The same word for word when read in the same {len(how)} steps, so it comes from the cuts: {steps[:12]}", flush=True)
    else: wrong(f"{what}. ALSO when read in the same steps, from token {next((k for k, (a, b) in enumerate(zip(t, x['tokens'])) if a != b), min(len(t), len(x['tokens'])))} on: {steps[:12]}")
print(f"{len(parted)} of {len(ended)} answers differ from the one alone, {cuts} of them only because of the cuts", flush=True)
print(", ".join(f"{k}: {v}" for k, v in counts.items()), f"| {held} went on from a kept chat", flush=True)
log()
for i, r, where, s, age in ended:
    x = r["texts"]; gap = max((b - a for a, b in zip(x, x[1:])), default=0)
    pauses.append(gap)
    if gap > PAUSE: wrong(f"request {i} {r['key']}: {gap:.2f} s without text in its answer")
    if where == "whole" and s["prompt_n"] > 1000 and r["due"]: overdue += 1; print(f"only reported: request {i} {r['key']}: {age:.1f} s, 1.5 times its fair share were {r['due']:.1f}, a fair share would have taken {r['fair']:.1f}", flush=True)
print(f"longest time without text in an answer: {max(pauses, default=0):.2f} s, over 0.5 s in {sum(p > 0.5 for p in pauses)} of {len(pauses)} answers, limit here {PAUSE} s", flush=True)
print(f"{len(over60)} of {len(ended)} requests were older than 60 s{chr(58) if over60 else chr(46)} {over60 or str()}", flush=True)
print(f"{overdue} long answers took more than 1.5 times their fair share (only reported)", flush=True)
if states:
    most = max(s["chats_bytes"] - s["above_bytes"] for *_, s, _ in ended)
    print(f"more requests than fit into memory: {crowds} times, {crowded:.0f} s in all. {sum(r.get('most', 0) >= 5 for _, r, *_ in ended)} requests saw that, {sum(s['again_n'] > 0 for *_, s, _ in ended)} read a part of their text again", flush=True)
    if not crowds: wrong("never more requests than fit into memory: this run proves too little")
    if most > room*1e6 + STATE: wrong(f"{most/1e6:.0f} MB, more than the limit of {room} MB and the first chat's state")
print(f"{alive} times there was nothing else to say for 5 s", flush=True)
print(f"text waited for {max(asides)/1e3:.2f} s at most, in {len([a for a in asides if a > 0])} answers. {unsent} were stopped while text waited", flush=True)
if os.environ.get("MP_HAND_OUT") != "0":
    if max(asides) > 2000: wrong("text waited for more than 2 s")
    if unsent < 5: wrong(f"only {unsent} answers were stopped while text waited: this run proves too little")
for where in ("whole", "stopped in its answer", "stopped while reading", "stopped before its first piece"):
    if counts[where] < 5: wrong(f"only {counts[where]} answers were {where}: this run proves too little")
finish()
