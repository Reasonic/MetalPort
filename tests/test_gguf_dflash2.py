"""DFlash2 drafting: the depth rule alone, then a tiny made-up model pair on the CPU against direct generation."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

from metalport.gguf import engine
from metalport.gguf.engine import Engine

FOLDER = Path(engine.__file__).parent
ROOT = FOLDER.parents[1]
PIN = ROOT / ".cache/qwen4-bench/iq4-60/llama.cpp-b13044"
# Libraries of the pinned source built with -DGGML_METAL=OFF -DGGML_LLAMAFILE=OFF, so no test can reach the GPU.
LIBS = Path(os.environ.get("METALPORT_CPU_LIBS", ROOT / ".cache/muse-draft/cpu/bin"))
needs_libs = pytest.mark.skipif(not (LIBS / "libllama.1.dylib").exists() or not PIN.exists(), reason="CPU libraries missing")

RULE = r"""
#include "draft_depth.h"
#include <cstdio>
#include <random>
// Share of plain generation's speed for a text whose tokens are right with chance q while the draft claims p.
static double speed(DraftDepth d, double q, double p, int fixed, int count) {
    std::mt19937_64 g(7);
    std::uniform_real_distribution<double> u(0,1);
    double ms = 0; long made = 0;
    for (int run=0; run<50; ++run) {
        d.reset();
        for (int n=0; n<count;) {
            int k = 0, kept = 1;
            const bool draft = fixed>=0 || d.wanted();
            if (draft) k = fixed>=0 ? fixed : d.choose(std::vector<double>(15,p),15);
            while (kept<=k && u(g)<q) ++kept;
            ms += draft ? d.draft+d.feed+d.check[k+1] : d.check[1];
            if (fixed<0) d.learn(kept);
            n += kept; made += kept;
        }
    }
    return made*d.check[1]/ms;
}
static DraftDepth table(double first, double row, double draft) {
    DraftDepth d;
    d.check = {0};
    for (int r=0; r<16; ++r) d.check.push_back(first+row*r);
    d.draft = draft; d.feed = 3;
    return d;
}
int main() {
    auto cheap = table(100,6,25), dear = table(100,20,50), full = table(100,100,25);
    std::printf("%d %d %d\n",cheap.possible(),dear.possible(),full.possible());
    for (auto & d : {cheap,dear,full})
        std::printf("%f %f %f %f %f\n",speed(d,.95,.95,-1,256),speed(d,.95,.95,15,256),speed(d,.4,.4,-1,256),speed(d,.4,.4,15,256),speed(d,.05,.98,-1,256));
    auto d = cheap;
    d.reset(); d.sure = .5;
    std::vector<double> p = {.9,.9,.4,.9};
    std::printf("%d ",d.choose(p,15));
    d.sure = 0;
    std::printf("%d %d %d\n",d.choose(p,15),d.choose(p,1),d.choose({},15));
}
"""


@pytest.fixture(scope="module")
def rule(tmp_path_factory):
    folder = tmp_path_factory.mktemp("rule")
    (folder / "rule.cpp").write_text(RULE)
    subprocess.run(["clang++", "-O2", "-std=c++17", f"-I{FOLDER}", folder / "rule.cpp", "-o", folder / "rule"], check=True)
    return [[float(x) for x in line.split()] for line in subprocess.check_output([folder / "rule"], text=True).splitlines()]


def test_rule_never_drafts_when_every_row_costs_a_full_pass(rule):
    assert rule[0] == [1, 1, 0]
    assert rule[3] == pytest.approx([1, rule[3][1], 1, rule[3][3], 1])


def test_rule_gains_on_easy_text_and_hardly_loses_on_hard_text(rule):
    for easy, easy_full, hard, hard_full, wrong in rule[1:3]:
        assert easy > 1.7 and easy > .97 * easy_full
        assert hard > .95 and hard > 1.3 * hard_full
        assert wrong > .92          # a draft that is sure and nearly always wrong


def test_minimum_probability_and_limits(rule):
    assert rule[4][0] == 2 and rule[4][1] >= 2 and rule[4][2] == 1 and rule[4][3] == 0


def build_worker(folder):
    """A worker that uses one CPU thread. More threads sum one query and many queries in another order."""
    text = (FOLDER / "engine.cpp").read_text()
    threads = "cp.n_threads = cp.n_threads_batch = 4;"
    assert text.count(threads) == 1
    (folder / "engine.cpp").write_text(text.replace(threads, threads.replace("4", "1")))
    for name in ("engine_plugins.h", "qwen4_mtp.h", "proposal_route.h", "dflash2.h", "draft_depth.h", "repeated_text.h", "chat_memory.h"):
        (folder / name).write_bytes((FOLDER / name).read_bytes())
    include = [f"-I{PIN / d}" for d in ("include", "common", "vendor", "vendor/sheredom", "ggml/include")]
    subprocess.run(["clang++", "-O1", "-std=c++17", "-Wno-deprecated-declarations", *include, folder / "engine.cpp", f"-L{LIBS}", "-lllama-common",
                    "-lllama", "-lggml", "-lggml-base", "-lggml-cpu", f"-Wl,-rpath,{LIBS}", "-o", folder / "metalport-engine"], check=True)
    return folder


class LlamaServer:
    """The pinned llama-server on a free port."""

    def __init__(self, model, *options):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.p = subprocess.Popen([LIBS / "llama-server", "-m", model, *options, "-c", "2048", "-t", "1", "-np", "1", "--host", "127.0.0.1", "--port", str(self.port)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def __enter__(self):
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1)
                break
            except OSError:
                time.sleep(.1)
        return self

    def __exit__(self, *_):
        self.p.terminate()
        self.p.wait(10)

    def post(self, path, **body):
        q = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(q, timeout=60))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    folder = build_worker(tmp_path_factory.mktemp("tiny"))
    for name, known in (("sure", "6"), ("unsure", "0.5"), ("start", "6"), ("half", "6")):       # start: a model that wants a start token. half: FP16 layers
        (folder / name).mkdir()
        subprocess.run([sys.executable, "-B", ROOT / "validation/gguf/t_draft_tiny.py", PIN / "gguf-py", folder / name / "target.gguf", folder / name / "draft.gguf", known, name], check=True)
    return folder


class Worker:
    def __init__(self, folder, pair="sure", context=2048, **env):
        env = {"MP_DRAFT_MODEL": folder / pair / "draft.gguf", "MP_DRAFT_COSTS": COSTS, **env}
        self.p = subprocess.Popen([folder / "metalport-engine", folder / pair / "target.gguf", str(context), "15", "dflash2"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env={**os.environ, **{k: str(v) for k, v in env.items() if v is not None}})
        self.info = json.loads(self.p.stdout.readline())

    def __call__(self, ids, count, mode="mtp", **extra):
        self.p.stdin.write(json.dumps(dict(ids=ids, max_tokens=count, predictor=mode, stop_eos=False, audit=True, **extra)).encode() + b"\n")
        self.p.stdin.flush()
        r = json.loads(self.p.stdout.readline())
        return r["tokens"], r["scores_sha256"], r["stats"]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.p.stdin.close()
        self.p.wait(10)


COSTS = "30,3," + ",".join(str(100 + 8 * i) for i in range(16))
IDS = [(i * i * i + i // 5 + 3) % 7 for i in range(1500)]


@needs_libs
@pytest.mark.skipif(not (LIBS / "llama-server").exists(), reason="official server missing")
@pytest.mark.parametrize("pair", ["sure", "start"])
def test_chat_has_the_same_start_as_llama_cpp(tiny, pair):
    """The chat helper drops a start token from the text, and the tokenizer has to add it again."""
    messages = [dict(role="user", content="ab<|end|>ab")]
    with LlamaServer(tiny / pair / "target.gguf", "--jinja") as server:
        theirs = server.post("/v1/chat/completions", messages=messages, max_tokens=4, temperature=0)["usage"]["prompt_tokens"]
        text = server.post("/apply-template", messages=messages)["prompt"]
        want = server.post("/tokenize", content=text, add_special=True, parse_special=True)["tokens"]
    with Worker(tiny, pair) as w:
        w.p.stdin.write(json.dumps(dict(messages=messages, max_tokens=4, predictor="direct", stop_eos=False)).encode() + b"\n")
        w.p.stdin.flush()
        stats = json.loads(w.p.stdout.readline())["stats"]
    assert want.count(257) == (pair == "start")
    assert stats["prompt_n"] == len(want) == theirs


@needs_libs
@pytest.mark.skipif(not (LIBS / "llama-server").exists(), reason="official server missing")
@pytest.mark.parametrize("pair", ["sure", "start"])
def test_one_shot_answers_start_like_llama_cpp(tiny, pair, monkeypatch):
    """metalport.gguf.backend sends token numbers to a server, so it has to ask for the start token itself."""
    from metalport.gguf import backend
    monkeypatch.setattr(backend, "check_binary", lambda *a, **k: LIBS / "llama-server")
    ids, tokens, _ = backend._complete(tiny / pair / "target.gguf", tiny, "stock", "ab<|end|>ab", 2048, 4)
    assert ids.count(257) == (pair == "start") and (ids[0] == 257) == (pair == "start")
    with Worker(tiny, pair) as w:
        w.p.stdin.write(json.dumps(dict(messages=[dict(role="user", content="ab<|end|>ab")], max_tokens=4, predictor="direct", stop_eos=False)).encode() + b"\n")
        w.p.stdin.flush()
        assert json.loads(w.p.stdout.readline())["stats"]["prompt_n"] == len(ids)


@needs_libs
def test_drafting_keeps_tokens_and_every_score(tiny):
    with Worker(tiny, MP_ENGINE_BATCH=64) as rules, Worker(tiny, MP_ENGINE_BATCH=64, MP_DRAFT_FIXED=1) as fixed:
        assert rules.info["plugin"] == "dflash2" and rules.info["max_depth"] == 15
        for n in (3, 250, 700):         # the draft window is 32 tokens, a cache page 256
            want = rules(IDS[:n], 600, "direct")
            for worker, depths in ((rules, (15,)), (fixed, (1, 4, 15))):
                for depth in depths:
                    got = worker(IDS[:n], 600, depth=depth)
                    assert got[:2] == want[:2]
                    assert 0 < got[2]["accepted_n"] < got[2]["draft_n"] and got[2]["rejections"]


@needs_libs
def test_only_fast_mode_drafts_across_a_cache_page(tiny):
    """250 tokens leave room for 5 drafted ones in the first page of 256 positions. Only fast mode checks 8 rows there."""
    with Worker(tiny, MP_DRAFT_FIXED=1) as w:
        got = {}
        for name, extra in dict(exact={}, fast=dict(rounded=True, audit=False), compared=dict(rounded=True)).items():
            w.p.stdin.write(json.dumps({**dict(ids=IDS[:250], max_tokens=9, predictor="mtp", depth=7, stop_eos=False, audit=True), **extra}).encode() + b"\n")
            w.p.stdin.flush()
            got[name] = json.loads(w.p.stdout.readline())
        assert got["fast"]["tokens"] == got["exact"]["tokens"] == got["compared"]["tokens"]
        rows = {name: r["stats"]["widths"] for name, r in got.items()}
        assert "8" in rows["fast"] and "8" not in rows["exact"] and rows["compared"] == rows["exact"]


@needs_libs
def test_depths_repeat_and_follow_the_table(tiny):
    with Worker(tiny) as a, Worker(tiny) as b, Worker(tiny, MP_DRAFT_COSTS="30,3," + ",".join(str(100 * i) for i in range(1, 17))) as dear:
        first, again, other = a(IDS[:90], 300)[2], a(IDS[:90], 300)[2], b(IDS[:90], 300)[2]
        assert first["widths"] == again["widths"] == other["widths"]
        assert first["draft"]["costs_ms"][:3] == [30, 3, 100]
        stats = dear(IDS[:90], 300)[2]
        assert stats["draft_n"] == 0 and stats["draft"]["can_pay"] is False


@needs_libs
def test_saved_prefix_restores_the_draft(tiny):
    # 640 tokens are saved: before the draft window of a 700 token prompt, inside that of a 650 token one.
    with Worker(tiny, MP_ENGINE_BATCH=64) as w:
        want = {n: w(IDS[:n], 200, "direct") for n in (700, 650)}
        for n, cached in ((700, 0), (700, 640), (650, 640), (650, 640), (700, 640)):
            got = w(IDS[:n], 200, cache_mb=64, rounded=True)        # longer than the target's window, see the next test
            assert got[:2] == want[n][:2] and got[2]["cache_n"] == cached and got[2]["accepted_n"] > 0


@needs_libs
def test_a_prefix_beyond_the_window_is_not_restored_in_exact_mode(tiny):
    """The saved state has no rows older than the window. The others move in the cache, and longer batches then round differently."""
    with Worker(tiny, MP_ENGINE_BATCH=64) as w:
        want = w(IDS[:1000], 60, "direct")
        for rounded in (False, True):
            w(IDS[:700], 5, "direct", cache_mb=64, rounded=rounded)
            tokens, scores, stats = w(IDS[:1000], 60, "direct", cache_mb=64, rounded=rounded)
            assert tokens == want[0] and stats["cache_n"] == (640 if rounded else 0)
            assert rounded or scores == want[1]


@needs_libs
@pytest.mark.parametrize("pair, routes, why", [("sure", "rows", ""), ("sure", "", "a library without one-row checks"), ("half", "rows", "f16")])
def test_exact_requests_draft_only_where_the_scores_are_proven(tiny, pair, routes, why):
    """On Metal a check of several rows uses other kernels than one row. The exact library prevents that for some formats."""
    with Worker(tiny, pair, MP_ENGINE_ROUTES=routes) as w:
        assert w.info["unproven_drafting"] == why
        want = w(IDS[:90], 60, "direct", exact=True)
        assert not want[2]["fallback"]
        for mode in ("lookup", "mtp"):
            got = w(IDS[:90], 60, mode, exact=True)
            assert got[:2] == want[:2] and got[2]["predictor"] == ("direct" if why else mode)
            assert bool(got[2]["draft_n"]) != bool(why) and why in got[2]["fallback"] and bool(got[2]["fallback"]) == bool(why)
            assert w(IDS[:90], 60, mode)[2]["draft_n"]          # fast mode may always draft


@needs_libs
def test_costs_are_measured_at_load(tiny):
    """Draft pass, feeding it, one check per row count, and the shorter draft pass."""
    with Worker(tiny, MP_DRAFT_COSTS=None) as w:
        report = w(IDS[:20], 30)[2]["draft"]
        assert len(report["costs_ms"]) == 2 + 16 + 1 and all(x > 0 for x in report["costs_ms"])


@needs_libs
@pytest.mark.parametrize("env", [dict(MP_DRAFT_COSTS="1,2,3"), dict(MP_DRAFT_SURE="2"), dict(MP_DRAFT_MODEL="missing.gguf")])
def test_bad_settings_stop_the_worker(tiny, env):
    with Worker(tiny, **env) as w:
        assert "error" in w.info


@needs_libs
def test_a_target_is_not_a_draft(tiny):
    with Worker(tiny, MP_DRAFT_MODEL=tiny / "sure/target.gguf") as w:
        assert "DFlash2" in w.info["error"]


@needs_libs
@pytest.mark.skipif(not (LIBS / "llama-server").exists(), reason="official server missing")
@pytest.mark.parametrize("pair", ["sure", "unsure"])
def test_same_drafts_as_llama_cpp(tiny, pair):
    """Same target tokens, and the same number of drafted and accepted tokens as the pinned llama-server."""
    with LlamaServer(tiny / pair / "target.gguf", "-md", tiny / pair / "draft.gguf", "--spec-type", "draft-dflash2", "--spec-draft-n-max", "15") as server, \
            Worker(tiny, pair, MP_DRAFT_FIXED=1) as w:
        for n in (10, 60, 150):
            r = server.post("/completion", prompt=IDS[:n], n_predict=90, temperature=0, top_k=1, ignore_eos=True, return_tokens=True, cache_prompt=False)
            tokens, _, stats = w(IDS[:n], 90)
            assert tokens == r["tokens"]
            assert (stats["draft_n"], stats["accepted_n"]) == (r["timings"]["draft_n"], r["timings"]["draft_n_accepted"])


def test_python_settings():
    for bad in (dict(plugin="dflash2"), dict(draft_model="x"), dict(plugin="qwen4-mtp", draft_model="x"), dict(predictor="draft"),
                dict(plugin="dflash2", draft_model="x", depth=16), dict(plugin="dflash2", draft_model="x", draft_sure=2), dict(batch=16),
                dict(plugin="dflash2", draft_model="x", replay=True)):
        with pytest.raises(ValueError, match="settings"):
            Engine("missing", backend="missing", **bad)


def test_exact_mode_keeps_to_the_exact_kernels(tmp_path):
    for name in ("m.gguf", "d.gguf"):
        (tmp_path / name).touch()
    with pytest.raises(ValueError, match="at most 7"):
        Engine(tmp_path / "m.gguf", backend=tmp_path, plugin="dflash2", draft_model=tmp_path / "d.gguf", depth=8)
