"""The kept graphs of build_t_qwen4_graphs: a tiny made-up model on the processor gets the same score bits with and without them."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from validation.gguf import build_t_qwen4_graphs as graphs

ROOT = Path(__file__).parents[1]
BACKEND = os.environ.get("MP_TEST_BACKEND")
LIBS = Path(os.environ.get("METALPORT_CPU_LIBS", ROOT / ".cache/muse-draft/cpu/bin"))
PIN = Path(os.environ["MP_TEST_METAL_SRC"]).parents[2] if os.environ.get("MP_TEST_METAL_SRC") else ROOT / ".cache/qwen4-bench/iq4-60/llama.cpp-b13044"

PROBE = r"""
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
// Prints a hash of all scores after each step, then how often a graph was used again.
int main(int, char ** argv) {
    const std::string plan = argv[2];
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048; cp.n_batch = cp.n_ubatch = 256; cp.n_threads = cp.n_threads_batch = 1; cp.kv_unified = false;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto * mem = llama_get_memory(ctx);
    auto * batch = llama_batch_ext_init(ctx);
    std::mt19937 rng(3);
    int pos = 0;
    // outputs: 0 none, 1 the last row, 2 all rows
    auto step = [&](int rows, int outputs, bool embeddings = false) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < rows; ++i) {
            llama_pos p = pos + i;
            const int at = llama_batch_ext_add_token(batch, 0, llama_token(rng()%7));
            llama_batch_ext_set_pos(batch, at, &p);
            llama_batch_ext_set_output_logits(batch, at, outputs == 2 || (outputs == 1 && i == rows-1));
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { printf("failed\n"); exit(4); }
        llama_synchronize(ctx);
        unsigned long long h = 1469598103934665603ull;
        auto add = [&](const float * x, int n) { for (int i = 0; i < 4*n; ++i) h = (h ^ ((const unsigned char *) x)[i])*1099511628211ull; };
        for (int i = 0; i < rows; ++i) if (outputs == 2 || (outputs == 1 && i == rows-1)) {
            add(llama_get_logits_ith(ctx, i), vocab);
            if (embeddings) if (const float * e = llama_get_embeddings_ith(ctx, i)) add(e, llama_model_n_embd(model));
        }
        printf("%d %d %016llx\n", rows, outputs, h);
        pos += rows;
    };
    step(40, 1);
    for (int turn = 0; turn < 60; ++turn) {
        step(1 + int(rng()%16), turn%5 == 4 ? 1 : turn%7 == 6 ? 0 : 2);
        if (plan == "remove" && turn%3 == 1) { pos -= 1 + int(rng()%3); llama_memory_seq_rm(mem, 0, pos, -1); }
        if (plan == "prompt" && turn%10 == 9) step(200, 1);
        if (plan == "clear" && turn%20 == 19) { llama_memory_clear(mem, true); pos = 0; step(30, 1); }
        if (plan == "embeddings" && turn%6 == 5) { llama_set_embeddings(ctx, true); step(1 + int(rng()%8), 2, true); llama_set_embeddings(ctx, false); }
        if (plan == "causal" && turn%6 == 5) { llama_set_causal_attn(ctx, false); step(4, 2); llama_set_causal_attn(ctx, true); }
        if (plan == "same") step(4, 2);
    }
    printf("used again %d\n", llama_perf_context(ctx).n_reused);
    llama_batch_ext_free(batch); llama_free(ctx); llama_model_free(model);
}
"""


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    if not BACKEND or not (LIBS / "libllama.1.dylib").exists() or not PIN.exists():
        pytest.skip("needs a build and the processor-only libraries")
    lib = tmp_path_factory.mktemp("graphs")
    # The built libllama on the processor-only libraries, so that nothing can reach the graphics chip.
    for f in LIBS.glob("libggml*.dylib"):
        shutil.copy2(f, lib / f.name)
    mine = lib / "libllama.1.dylib"
    shutil.copy2(Path(BACKEND) / "fast/libllama.1.1.1.dylib", mine)
    for name in ("metal", "blas"):
        (lib / "empty.c").write_text("")
        subprocess.run(["clang", "-dynamiclib", lib / "empty.c", "-install_name", f"@rpath/no-{name}.dylib", "-o", lib / f"no-{name}.dylib"], check=True)
        subprocess.run(["install_name_tool", "-change", f"@rpath/libggml-{name}.1.dylib", f"@rpath/no-{name}.dylib", mine], check=True, stderr=subprocess.DEVNULL)
    subprocess.run(["codesign", "-f", "-s", "-", mine], check=True, stderr=subprocess.DEVNULL)
    linked = subprocess.check_output(["otool", "-L", *lib.glob("*.dylib")], text=True)
    assert "ggml-metal" not in linked and "Metal.framework" not in linked
    (lib / "probe.cpp").write_text(PROBE)
    subprocess.run(["clang++", "-O1", "-std=c++17", f"-I{PIN}/include", f"-I{PIN}/ggml/include", lib / "probe.cpp", mine, lib / "libggml.1.dylib", lib / "libggml-base.1.dylib",
                    f"-Wl,-rpath,{lib}", "-o", lib / "probe"], check=True)
    subprocess.run([sys.executable, "-B", ROOT / "validation/gguf/t_draft_tiny.py", PIN / "gguf-py", lib / "target.gguf", lib / "draft.gguf", "6", "sure"], check=True)
    return lib


def run(lib, plan, **env):
    keep = {k: v for k, v in os.environ.items() if not k.startswith(("MP_", "DYLD_", "LLAMA_"))}
    lines = subprocess.run([lib / "probe", lib / "target.gguf", plan], check=True, capture_output=True, text=True, env={**keep, **env}, timeout=300).stdout.splitlines()
    return lines[:-1], int(lines[-1].split()[-1])


@pytest.mark.parametrize("plan", ["mixed", "remove", "prompt", "clear", "embeddings", "causal", "same"])
def test_the_scores_stay_the_same_bit_for_bit(probe, plan):
    new, again = run(probe, plan)
    old, before = run(probe, plan, MP_M2_NO="GRAPHS")
    assert len(new) > 60 and new == old
    assert again > before


def test_a_limit_and_no_kept_graph_after_a_change():
    code = graphs.CODE
    assert graphs.KEEP == 8 and "mp_graphs.size() >= 8" in code and code.index("mp_graphs.erase(oldest)") < code.index("auto & next")
    text = Path(PIN / graphs.CONTEXT)
    if not text.exists():
        pytest.skip("needs llama.cpp's source")
    new = graphs.context(text.read_text())
    assert new.count("mp_graphs_drop();") == 4      # the end, a new reservation, a changed memory, a measuring graph
    reserve = new[new.index("void llama_context::sched_reserve() {"):]
    assert reserve.index("mp_graphs_drop();") < reserve.index("sched_new({")


@pytest.mark.parametrize("env, want", [({}, None), ({"MP_M2_NO": "STREAMGATE"}, "STREAMGATE"), ({"MP_M2_NO": "GRAPHS"}, "GRAPHS"), ({"MP_GRAPHS": "0"}, "GRAPHS"), ({"MP_GRAPHS": "1"}, None)])
def test_qwen4_keeps_its_graphs_unless_told_not_to(env, want):
    from metalport.gguf import engine
    assert {**env, **engine._without_graphs(env, "qwen4exp")}.get("MP_M2_NO") == want


@pytest.mark.parametrize("env, want", [
    ({}, "GRAPHS"), ({"MP_M2_NO": ""}, "GRAPHS"), ({"MP_M2_NO": "STREAMGATE"}, "STREAMGATE,GRAPHS"), ({"MP_M2_NO": "GRAPHS,ROWS"}, "GRAPHS,ROWS"),
    ({"MP_GRAPHS": "1"}, None), ({"MP_GRAPHS": "1", "MP_M2_NO": "ROWS"}, "ROWS"), ({"MP_GRAPHS": "0"}, "GRAPHS")])
def test_other_models_keep_none_unless_asked_and_other_switches_stay(env, want):
    from metalport.gguf import engine
    assert {**env, **engine._without_graphs(env, "muse-glimmer")}.get("MP_M2_NO") == want
    assert {**env, **engine._without_graphs(env)}.get("MP_M2_NO") == want
    assert "MP_GRAPHS" in engine.SWITCHES
