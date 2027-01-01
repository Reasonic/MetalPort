"""Answers with a temperature through the server, Muse: python sampled_own.py BACKEND MODEL DRAFT. Run inside the folder's repo."""
import json, sys, threading, time, urllib.request, urllib.error
from metalport.gguf.engine import Engine
from metalport.gguf import service
ask = [dict(role="user", content="Tell a short story about a lighthouse keeper who repairs clocks.")]
e = Engine(sys.argv[2], backend=sys.argv[1], context=8192, plugin="dflash2", draft_model=sys.argv[3], mode="fast", predictor="mtp", beginning="auto", chats_mb=None)
faults = 0
def post(**more):
    q = urllib.request.Request(f"http://127.0.0.1:{s.server_port}/v1/chat/completions", json.dumps(dict(messages=ask, max_tokens=300, **more)).encode(), {"Content-Type": "application/json"})
    try: r = json.loads(urllib.request.urlopen(q, timeout=90).read())
    except urllib.error.HTTPError as x: return x.code, json.loads(x.read())["error"]["message"]
    m = r["choices"][0]["message"]; return (m.get("reasoning_content") or "") + " | " + (m["content"] or "")
def same(name, a, b, wanted=True):
    global faults; ok = (a == b) == wanted; faults += not ok
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    print(f"{'ok   ' if ok else 'FAULT'} {name}: {'the same' if a == b else f'another text from character {n} of {len(a)}'}", flush=True)
s = service.make_server(e, 0); threading.Thread(target=s.serve_forever, daemon=True).start()
W = dict(temperature=0.8, top_p=0.95, top_k=40)
post(); plain = post(); again = post(); one = post(temperature=1, top_k=1, seed=3)
same("without settings, twice", plain, again); same("top_k 1 and the best token", plain, one)
a, b, c = post(**W, seed=7), post(**W, seed=7), post(**W, seed=8)
same("the same seed", a, b); same("another seed", a, c, False); same("no seed, twice", post(**W), post(**W), False)
asks = dict(plain={}, a=dict(W, seed=7), c=dict(W, seed=8), hot=dict(temperature=1.5, seed=7)); got = {}
ts = [threading.Thread(target=lambda k=k, v=v: got.update({k: post(**v)})) for k, v in asks.items()]; [t.start() for t in ts]; [t.join() for t in ts]
print("four at once, each against the same alone (texts may part where two words are practically tied):")
for k, x in (("plain", plain), ("a", a), ("c", c)): n = next((i for i, (p, q) in enumerate(zip(got[k], x)) if p != q), len(x)); print(f"   {k}: the same for {n} of {len(x)} characters")
whole = plain.split(" | ", 1)[1]
if len(whole) > 60:
    cut = whole[40:52]; got2 = post(stop=[cut, "never there"]).split(" | ", 1)[1]; same(f"stop text {cut!r}", got2, whole[:whole.find(cut)])
else: print("note: the answer without reasoning is too short here to try a stop text:", repr(whole))
same("settings that change nothing", plain, post(presence_penalty=0, frequency_penalty=0, tools=[], stop=None, logprobs=False, n=1, user="x"))
text = ask[0]["content"]; ask = [dict(role="user", content=[dict(type="text", text=text[:9]), dict(type="text", text=text[9:])])]; same("the question in two parts", plain, post())
ask = [dict(role="user", content=[dict(type="image_url", image_url=dict(url="x"))])]; print("picture:", post()); ask = [dict(role="user", content=text)]
print("refused:", post(temperature=3), post(seed=-1)); print("a:", a[:160]); print("hot:", got["hot"][:160]); print("faults:", faults)
s.shutdown(); e.close(); sys.exit(faults > 0)
