"""A question, a rest that is longer than the weights are held ready, another question: python rest_own.py BACKEND MODELS. The server has to live, and the answers have to be those without the rest.
CORE_KEEP=5 makes the time short. Two rests, because the second one begins while the watch over the weights has ended once."""
import json, os, subprocess, sys, time, urllib.request
backend, models = sys.argv[1:3]; name = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"; PORT = 8379; KEEP = 5; bad = []
ASKS = [f"The label of this chat says {w}. Say the word on the label, then write a long text about {t}." for w, t in (("heron", "how tides work"), ("plover", "an old map"))]
def ask(text):
    began = time.time(); body = dict(messages=[dict(role="user", content=text)], max_tokens=120, stream=False)
    with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=60) as r: m = json.load(r)["choices"][0]["message"]
    return (m.get("reasoning_content") or "") + (m.get("content") or ""), time.time() - began
def turns(a, b):
    at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), 0)
    return f"from letter {at} on: {a[max(0, at-40):at+30]!r}, before {b[at:at+30]!r}"
def forget(): urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chats", method="DELETE"), timeout=60).read()
p = subprocess.Popen([sys.executable, "-B", "-m", "metalport", "gguf", "serve", "--backend", backend, "--mode", "fast", "--model", f"{models}/{name}", "--plugin", "dflash2", "--predictor", "draft", "--draft-model", f"{models}/dflash-{name}", "--port", str(PORT), "--beginning", "off", "--chats-mb", "4096"], env={**os.environ, "CORE_KEEP": str(KEEP)})
try:
    while True:
        try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2).read(); break
        except OSError:
            if p.poll() is not None: sys.exit("the server did not start")
            time.sleep(0.3)
    ask(ASKS[0]); forget()      # the first answer of a server has no guessed beginning yet, so its rounds have other sizes and it may be rounded into another text
    first = []
    for q in ASKS: first.append(ask(q)); forget()
    print("without a rest, whole answers:", " ".join(f"{t:.2f} s" for _, t in first), flush=True)
    for turn in range(3):
        time.sleep(KEEP*2 + 1)
        try: text, t = ask(ASKS[turn % 2])
        except OSError as e: bad.append(f"no answer after rest {turn+1}: {e}, the server {'lives' if p.poll() is None else 'has ended'}"); break
        same = text == first[turn % 2][0]; print(f"after a rest of {KEEP*2 + 1} s: {t:.2f} s, {'the same answer' if same else 'ANOTHER ANSWER: ' + turns(text, first[turn % 2][0])}", flush=True); forget()
        if not same: bad.append(f"another answer after rest {turn+1}")
finally:
    p.terminate()
    try: p.wait(20)
    except subprocess.TimeoutExpired: p.kill()
print("faults:", bad or "none"); sys.exit(bool(bad))
