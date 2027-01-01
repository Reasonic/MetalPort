"""The sources of Qwen4 prompts in pieces, and the order of their steps. Nothing here uses the GPU or the Neural Engine."""
import os
from pathlib import Path
import subprocess

import pytest

from validation.gguf import build_modes, build_replay_prune, build_t_m2_prompt as m2, build_t_muse_halves as halves, build_t_qwen4_draft as draft, build_t_qwen4_pieces as pieces, build_t_tree as tree
from validation.gguf.build_prefill import HOST
from validation.gguf.build_prefill_v2 import MATMUL

SOURCE = os.environ.get("MP_TEST_METAL_SRC")
needs_source = pytest.mark.skipif(not SOURCE, reason="needs the pinned Metal sources")


@pytest.fixture(scope="module")
def built():
    names = {**build_modes.hashes("exactAllRelease"), **build_modes.hashes("fastTileChain"), **halves.HASHES}
    raw = {name: (Path(SOURCE) / name).read_text() for name in names}
    return [build_modes.patch_sources(raw, mode, pieces=on) for mode, on in (("fastTileChain", True), ("fastTileChain", False), ("exactAllRelease", True))]


@needs_source
def test_only_fast_mode_with_pieces_changes(built):
    fast, *others = built
    assert all("mp_read_" not in "".join(src.values()) for src in others)
    host = fast[HOST]
    # Results are added before anything else looks at the node, and a product goes to the Neural Engine before the GPU's kernels are asked.
    assert host.count("    mp_read_settle(ctx, idx);\n") == 1 and host.index("    mp_share_settle(ctx, idx);\n") < host.index("    mp_read_settle(ctx, idx);\n")
    assert host.count("if (mp_read_begin(ctx, idx)) return 1;\n        if (mp_slim_encode(ctx, op)) return 1;") == 1
    assert "@available(macOS 26, *)" in fast[m2.DEVICE][fast[m2.DEVICE].index("static bool mp_read_load("):]
    assert "@SHAPES@" not in "".join(fast.values()) and "@LEAST@" not in "".join(fast.values())


@needs_source
def test_exact_kernels_have_a_switch_and_only_without_a_matrix_unit(built):
    host = built[0][HOST]
    for name in ("HEADS", "DELTA", "INDEX"):
        assert host.count(f'mp_read_part(ctx, "{name}")') == 1
    assert "return !ggml_metal_device_get_props(ctx->dev)->has_tensor && " in host


@needs_source
def test_new_kernels_are_for_chips_without_a_matrix_unit(built):
    guards, seen = [], []
    for line in built[0][MATMUL].splitlines():
        if line.startswith("#if"): guards.append(line.strip())
        elif line.startswith("#endif"): guards.pop()
        elif "kernel void kernel_mp_read_" in line: seen.append(guards[-1])
    assert seen == ["#ifndef GGML_METAL_HAS_TENSOR"]*3


@needs_source
def test_the_graph_composes_with_the_other_changes():
    root = Path(SOURCE).parents[2]
    before = {**halves.sources(), **tree.sources(), **draft.sources()}
    after = pieces.sources(before)
    assert set(after) == {*before, pieces.GRAPH, pieces.HEADER} and pieces.GRAPH in draft.sources()
    head = after[pieces.HEADER]((root / pieces.HEADER).read_text())
    assert head.count("int mp_pieces(") == 1
    first = head.index("struct llama_model_qwen4exp ")
    assert "graph_nodes_per_tensor() const override { return 64; }" in head[first:head.index("\n};\n", first)]


@needs_source
def test_the_models_load_before_the_first_prompt_and_nothing_waits_for_them(built):
    context, device = built[0]["ggml-metal-context.m"], built[0][m2.DEVICE]
    start = context.index("ggml_metal_t ggml_metal_init(")
    assert context.count("mp_read_warm();") == 1 and start < context.index("mp_read_warm();") < context.index("\n}\n", start)
    warm = device[device.index("void mp_read_warm(void) {"):device.index("bool mp_read_open(")]
    assert device.count("mp_read_load(s, columns") == 1 and warm.index("dispatch_async(queue") < warm.index("mp_read_load(s, columns")
    opened = device[device.index("bool mp_read_open("):device.index("static bool mp_read_memory(")]
    assert "__atomic_load_n(&s->ready, __ATOMIC_ACQUIRE)) continue;" in opened and "mp_read_load" not in opened


def test_the_library_asks_for_the_switch_in_all_places():
    """All three places have to agree: the graph, the order of its nodes and the hand-over."""
    from metalport.gguf import engine
    assert "MP_READ_NE" in engine.SWITCHES
    assert '!on || std::strcmp(on, "1")' in pieces.CODE and 'if (on && !strcmp(on, "1")) folder = getenv("MP_SHARE");' in pieces.DEVICE_CODE and "if (!on || " in pieces.ORDER_CODE


def test_the_scheduler_gets_one_view_of_each_input_for_a_piece():
    steps = pieces.CODE[pieces.CODE.index("    const auto open = [&]"):]
    assert "part(" not in steps
    for name in ("keys", "values", "cells", "pool", "tail"):
        assert pieces.CODE.count(f"p.{name} = part(") == 1


@pytest.mark.parametrize("count", [2, 3, 4])
def test_steps_come_in_an_order_that_every_piece_can_follow(count, layers=5):
    """The loop of mp_pieces(), with what each step needs."""
    late, steps, done = min(count, 3), layers*count, []
    for t in range(steps + late):
        for name, i in (("close", t - late), *([("middle", t - 1), ("open", t)] if count == 2 else [("open", t), ("middle", t - 1)])):
            if not 0 <= i < steps: continue
            il, k = divmod(i, count)
            if name == "open": assert not il or ("close", il - 1, k) in done
            if name == "middle": assert ("open", il, k) in done and (not k or ("middle", il, k - 1) in done)      # it goes on with the state of the piece before
            if name == "close": assert ("middle", il, k) in done
            # A product has GPU work beside it: something comes between the step that starts it and the one that needs it.
            if i and i < steps - 1:
                if name == "middle": assert done[-1] != ("open", il, k)
                if name == "close": assert done[-1] != ("middle", il, k)
            done.append((name, il, k))
    assert len(done) == len(set(done)) == 3*steps


def test_piece_sizes_cover_the_prompt_and_fit_the_models(tmp_path):
    text = pieces.CODE[pieces.CODE.index("static int mp_piece_sizes("):pieces.CODE.index("ggml_tensor * llama_model_qwen4exp::graph::mp_product")]
    text = pieces.fill(text, LARGE=pieces.SIZES[0], START=pieces.START, MOST=pieces.MOST)
    (tmp_path / "sizes.cpp").write_text("#include <algorithm>\n#include <cstdio>\n#include <cstdlib>\n" + text +
        'int main() { for (int n = 1; n <= 5000; ++n) { int s[6], c = mp_piece_sizes(n, s); for (int i = 0; i < c; ++i) std::printf("%d ", s[i]); std::puts(""); } }')
    subprocess.run(["clang++", "-std=c++17", tmp_path / "sizes.cpp", "-o", tmp_path / "sizes"], check=True)
    for size in (None, "1024"):
        env = {k: v for k, v in os.environ.items() if k != "MP_READ_PIECE"} | ({"MP_READ_PIECE": size} if size else {})
        rows = [list(map(int, line.split())) for line in subprocess.run([tmp_path / "sizes"], env=env, capture_output=True, text=True, check=True).stdout.splitlines()]
        for n, s in enumerate(rows, 1):
            assert not s or (sum(s) == n and len(s) <= pieces.MOST and max(s) <= pieces.SIZES[0] and min(s) > 0)
        assert not rows[510] and not rows[4096]
        assert not any(rows[:pieces.START - 1])
        if not size:        # two pieces for every length from there on, also for 128*k + 1 tokens, which once left a third one of a single token
            assert all(len(s) == 2 and min(s) >= pieces.LEAST for s in rows[pieces.START - 1:4096])
        assert rows[4095] == ([1024]*4 if size else [2048]*2)


@pytest.mark.parametrize("rounded, cache, halves, shared", [(True, 0, True, 0), (True, 1, True, 0), (False, 0, False, 0), (True, 0, False, 0), (True, 0, False, 1)])
def test_fast_mode_without_a_cache_reads_without_extra_stops(tmp_path, rounded, cache, halves, shared):
    """Kept chats and shared beginnings add no stop either: their state is saved where a batch ends anyway. Compiles the loop of the shipped worker. Without halves, as for Muse and on an M5, every batch but the last is full."""
    from validation.gguf import build_t_expert_worker as worker
    cpp, _ = worker.sources("safe4")
    loop = cpp[cpp.index("    std::vector<int> stops;"):cpp.index("    const int rows=int(")] + cpp[cpp.index("    std::vector<int> ends;\n    for (int i=0; i<n;)"):cpp.index("    ProposalSource * stateful")]
    assert "chats" not in loop
    (tmp_path / "loop.cpp").write_text(f"#include <algorithm>\n#include <cstdio>\n#include <vector>\nint main() {{ const bool hybrid = true, rounded = {str(rounded).lower()}, halves = {str(halves).lower()}; const int keep = 4, cap = {cache}, shared_cap = {shared}; for (int n=1; n<=13000; ++n) {{\n"
                                       + loop + 'for (int e: ends) std::printf("%d ", e); std::puts(""); } }')
    subprocess.run(["clang++", "-std=c++17", "-O1", tmp_path / "loop.cpp", "-o", tmp_path / "loop"], check=True)
    rows = [list(map(int, line.split())) for line in subprocess.run([tmp_path / "loop"], capture_output=True, text=True, check=True).stdout.splitlines()]
    for n, ends in enumerate(rows, 1):
        assert ends[-1] == n and all(0 < b - a <= 4096 for a, b in zip([0, *ends], ends))
        if cache or not rounded: assert n <= 4 or n - 4 in ends
        elif halves: assert len(ends) == -(-n // 4096) and (n <= 4096 or min(b - a for a, b in zip([0, *ends], ends)) >= 512)
        else: assert ends == [*range(4096, n, 4096), n]


def test_two_parts_of_an_input_are_as_good_as_15_bits():
    """The numbers of kernel_mp_read_inputs and kernel_mp_read_add. Both parts have to fit into INT8."""
    import numpy as np
    r = np.random.default_rng(1)
    x = r.normal(size=(64, 2048)); x[:, 7] *= 60          # one column with very large inputs
    w = r.normal(size=(256, 2048)); scale = np.abs(w).max(1, keepdims=True)/127; codes = np.rint(w/scale)
    step = np.abs(x).max(1, keepdims=True)/16256
    v = np.clip(np.rint(x/step), -16256, 16256); high = np.rint(v/128); low = v - 128*high
    assert max(np.abs(high).max(), np.abs(low).max()) <= 127
    got = ((high @ codes.T).astype(np.float64)*128 + low @ codes.T)*step*scale.T
    want = x @ (codes*scale).T
    one = np.rint(x/(step*128)) @ codes.T*step*128*scale.T
    error = lambda a: np.linalg.norm(a - want)/np.linalg.norm(want)
    assert error(got) < 1e-3 and error(one) > 20*error(got)


def test_only_nodes_that_need_a_product_wait_for_it(tmp_path):
    """The opening of a piece does not wait for the other piece's output product, which is read right behind the next handed-over product."""
    from validation.gguf.build_t_cores import fill
    code = fill(pieces.HOST_CODE, SHAPES=", ".join("{%d, %d}" % s for s in pieces.SHAPES), LEAST=pieces.LEAST)
    rule = code[code.index("static void mp_read_join("):code.index("// Hands a product to the Neural Engine.")]
    (tmp_path / "t.cpp").write_text(r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
enum { GGML_OP_NONE, GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_TYPE_F32, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0 };
struct ggml_tensor { int op, type; int64_t ne[2]; ggml_tensor * src[2]; const char * name; };
#define GGML_ABORT(...) (std::printf("abort "), std::printf(__VA_ARGS__), std::puts(""), std::exit(0))
struct op_ { std::vector<ggml_tensor *> all; int enc = 0; int n_nodes() const { return all.size(); } ggml_tensor * node(int i) const { return all[i]; } };
typedef op_ * ggml_metal_op_t;
struct mp_read_work { const ggml_tensor * op; uint64_t value; void finish(ggml_metal_op_t) const { std::printf("join %s\n", op->name); } };
static struct { uint64_t graph = 1; std::vector<mp_read_work> open; } mp_read_all;
static uint64_t mp_pair_graph() { return 1; }
static void mp_pair_join_at(int, uint64_t) {}
static void ggml_metal_op_concurrency_reset(ggml_metal_op_t) {}
static bool mp_apart(const ggml_tensor * a, const ggml_tensor * b) { return a != b; }
""" + rule + r"""
int main() {
    ggml_tensor w = {GGML_OP_NONE, GGML_TYPE_Q5_K, {2048, 12288}, {}, "w"}, x = {GGML_OP_NONE, GGML_TYPE_F32, {2048, 1024}, {}, "x"};
    ggml_tensor out = {GGML_OP_MUL_MAT, 0, {2048, 1024}, {&w, &x}, "out"}, a = {GGML_OP_ADD, 0, {2048, 1024}, {&x}, "a"}, b = {GGML_OP_ADD, 0, {2048, 1024}, {&x}, "b"}, in = {GGML_OP_MUL_MAT, 0, {12288, 1024}, {&w, &b}, "in"};
    ggml_tensor other = {GGML_OP_ADD, 0, {2048, 1024}, {&x}, "other"}, reader = {GGML_OP_ADD, 0, {2048, 1024}, {&other, &out}, "reader"};
    op_ g; g.all = {&a, &b, &in, &other, &reader};
    mp_read_all.open.push_back({&out, 1});
    for (int i = 0; i < 3; ++i) { mp_read_settle(&g, i); std::printf("%s open %zu\n", g.all[i]->name, mp_read_all.open.size()); }
    mp_read_check(&g, 0, 2);
    mp_read_settle(&g, 3); std::printf("other open %zu\n", mp_read_all.open.size());      // could be calculated together with its neighbour
    mp_read_all.open.push_back({&out, 1});
    mp_read_check(&g, 3, 2);
}
""")
    subprocess.run(["clang++", "-std=c++17", "-Wno-unused-function", tmp_path / "t.cpp", "-o", tmp_path / "t"], check=True)
    assert subprocess.run([tmp_path / "t"], text=True, capture_output=True, check=True).stdout.splitlines() == [
        "a open 1", "b open 1", "in open 1", "join out", "other open 0", "abort MetalPort: reader was calculated before its input from the Neural Engine"]


@pytest.mark.parametrize("chip, macos, models, env, want", [
    ("M4 Max", 26, True, {}, "0"), ("M4 Max", 26, True, {"MP_READ_NE": "1"}, "1"), ("M4 Max", 26, False, {}, None), ("M4 Max", 15, True, {}, None), ("M5", 26, True, {}, None), ("M2", 26, True, {}, None)])
def test_only_an_m4_max_with_the_models_reads_on_the_neural_engine_and_only_if_asked(tmp_path, monkeypatch, chip, macos, models, env, want):
    from metalport.gguf import engine
    monkeypatch.setattr(engine, "_chip", lambda: ["Apple", *chip.split()])
    monkeypatch.setattr(engine, "_macos", lambda: macos)
    (tmp_path / "share").mkdir()
    if models:
        for name in pieces.NAMES:
            (tmp_path / "share" / name).mkdir()
    assert engine._pieces(tmp_path, env).get("MP_READ_NE") == want


@pytest.mark.parametrize("chip", ["M1", "M1 Ultra", "M2", "M2 Pro", "M3", "M3 Ultra", "M4", "M4 Pro", "M4 Max", "M5", "M5 Pro", "M5 Max"])
def test_qwen4_stays_off_the_neural_engine_on_every_chip_unless_asked(tmp_path, monkeypatch, chip):
    """It waits for longer tests. What the worker gets is what counts, with all models there."""
    from metalport.gguf import engine
    monkeypatch.setattr(engine, "_chip", lambda: ["Apple", *chip.split()])
    monkeypatch.setattr(engine, "_macos", lambda: 26)
    for name in pieces.NAMES:
        (tmp_path / "share/m5" / name).mkdir(parents=True)
        (tmp_path / "share" / name).mkdir()
    assert engine._pieces(tmp_path, {}).get("MP_READ_NE", "0") == "0"
    env = {"MP_READ_NE": "1"}
    assert {**env, **engine._pieces(tmp_path, env)}["MP_READ_NE"] == "1"


def test_only_qwen4_with_full_batches_is_read_in_halves():
    """Muse lost 20% at 4,270 tokens on an M4 Max, and batches of 2,048 tokens would make four passes of three."""
    from metalport.gguf import engine
    cpp = Path(engine.__file__).with_name("engine.cpp").read_text()
    assert cpp.count("const bool halves = rounded && hybrid && int(settings.n_batch) >= 4096;") == 1 and cpp.count("if (halves && end < n") == 1
