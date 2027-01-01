"""Several requests at once through the server with Muse: python http_many.py BACKEND MODELS. One of them hangs up in between. Every chat has a code word of its own."""
import http.client, json, subprocess, sys, threading, time, urllib.request
backend, models = sys.argv[1:3]
name = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"; PORT = 8378; faults = []
WORDS = "heron falcon plover osprey linnet magpie kestrel curlew".split()
TOPICS = ["a lighthouse keeper who repairs clocks", "why bread rises", "a train that is never late", "how tides work", "two sisters and a boat", "growing tomatoes on a balcony", "an old map", "the first snow in a village"]
FILL = "The office by the harbour keeps a list of boats, their owners and the days on which they left. Nobody has checked it for years, and some names are crossed out twice. "

def body(n, sentences=0, ask=None):
    text = "".join(f"{i+1}. {FILL}" for i in range(sentences))
    return [dict(role="user", content=f"The code word of this chat is {WORDS[n]}. {text}{ask or f'Begin your answer with the code word, then write a long text about {TOPICS[n]}.'}")]

class Ask(threading.Thread):
    def __init__(self, n, messages, count, hang=None):
        super().__init__(); self.n, self.messages, self.count, self.hang = n, messages, count, hang
        self.first = self.end = self.use = None; self.text = ""; self.times = []
        self.began = time.time(); self.start()
    def run(self):
        c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
        c.request("POST", "/v1/chat/completions", json.dumps(dict(messages=self.messages, max_tokens=self.count, stream=True, stream_options=dict(include_usage=True))), {"Content-Type": "application/json"})
        answer = c.getresponse()
        for line in answer:
            if not line.startswith(b"data: {"): continue
            e = json.loads(line[6:])
            if "error" in e: faults.append(f"chat {self.n}: {e}"); break
            self.use = e.get("usage") or self.use
            for x in e["choices"]:
                new = "".join(v for k, v in x["delta"].items() if k != "role")
                if new:
                    self.times.append(time.time()); self.first = self.first or time.time(); self.text += new
            if self.hang and len(self.text) > self.hang: answer.close(); break
        c.close(); self.end = time.time()
    def done(self):
        self.join()
        said = self.text.lower()
        if WORDS[self.n] not in said or any(w in said for w in WORDS if w != WORDS[self.n]): faults.append(f"chat {self.n}: wrong code word in {self.text[:200]!r}")
        return self
    @property
    def wait(self): return (self.first or self.end) - self.began
    def line(self):
        n = self.use["completion_tokens"] if self.use else 0
        gap = max((b - a for a, b in zip(self.times, self.times[1:])), default=0)
        return f"chat {self.n}: prompt {self.use and self.use['prompt_tokens']}, first text {self.wait:.2f} s, {n} tokens, {n/max(1e-6, self.end - (self.first or self.began)):.1f} tokens/s, longest pause {gap:.2f} s"

def against(a, b):
    at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    return "the same text as alone" if a == b else f"turns off at letter {at} of {len(a)}: {a[max(0, at-50):at+30]!r}, alone {b[at:at+30]!r}"

def forget():
    urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chats", method="DELETE"), timeout=60).read()

cmd = [sys.executable, "-B", "-m", "metalport", "gguf", "serve", "--backend", backend, "--mode", "fast", "--model", f"{models}/{name}", "--plugin", "dflash2", "--predictor", "draft", "--draft-model", f"{models}/dflash-{name}", "--port", str(PORT), "--chats-mb", "4096"]
p = subprocess.Popen(cmd)
try:
    while True:
        try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2).read(); break
        except OSError:
            if p.poll() is not None: sys.exit("the server did not start")
            time.sleep(0.3)
    for n in (6, 7): Ask(n, body(n), 60).done()
    alone = {}
    for n in range(4):
        forget(); a = alone[n] = Ask(n, body(n), 250).done(); print("alone,", a.line(), flush=True)
    print(f"   it says: {alone[0].text[:300]!r}")
    for many in (2, 4):
        forget(); every = [Ask(n, body(n), 250) for n in range(many)]
        for a in every: a.done()
        tokens = sum(a.use["completion_tokens"] for a in every)
        print(f"== {many} at once: {tokens/(max(a.end for a in every) - min(a.first for a in every)):.1f} tokens/s in total", flush=True)
        for a in every:
            print("  ", a.line(), "|", against(a.text, alone[a.n].text), flush=True)
    for what, sentences, count, wait in (("a long answer", 0, 500, 2.5), ("a long prompt", 130, 60, 1)):
        forget(); long = Ask(5, body(5, sentences), count); time.sleep(wait); short = Ask(4, body(4, 0, "Say only the code word."), 60).done(); long.done()
        print(f"== a short question beside {what}\n  ", short.line(), "\n  ", long.line(), flush=True)
    forget(); print("alone again:", against(Ask(0, body(0), 250).done().text, alone[0].text), flush=True)
    for hang in (300, 300, 20):
        forget(); gone = Ask(1, body(1), 3000, hang=hang); stay = Ask(0, body(0), 250); gone.join(); cut = time.time(); stay.done(); t = time.time(); forget(); t = time.time() - t
        print(f"== one of two hangs up after {cut - gone.began:.1f} s\n  ", stay.line(), f"\n   all quiet {t:.2f} s after the other one's end;", against(stay.text, alone[0].text), flush=True)
        if t > 2: faults.append("the one that hung up went on")
finally:
    p.terminate()
    try: p.wait(20)
    except subprocess.TimeoutExpired: p.kill()
print("faults:", faults or "none"); sys.exit(bool(faults))
