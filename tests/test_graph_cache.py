import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from metalport.gguf import engine
from validation.gguf import build_graph_cache as cache

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.getenv("MP_TEST_LLAMA_SRC", ROOT / ".cache/qwen4-bench/iq4-60/llama.cpp-b13044"))
RELEASE = Path(os.getenv("MP_TEST_LLAMA_LIB", ROOT / ".cache/qwen4-bench/llama-b13044"))

# A small context around the patched functions, using real ggml schedulers on
# the CPU. The model keeps a persistent state, so a wrong or late step shows.
HARNESS = r"""
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include <array>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <unordered_map>
#include <vector>
#define LLAMA_LOG_ERROR(...) std::fprintf(stderr, __VA_ARGS__)
#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

enum llm_graph_type { LLM_GRAPH_TYPE_DEFAULT, LLM_GRAPH_TYPE_ENCODER, LLM_GRAPH_TYPE_DECODER, LLM_GRAPH_TYPE_DECODER_MTP };
constexpr int DIM = 16;
int LAYERS = 12;
bool lie = false, fail_build = false;
struct llama_ubatch {
    uint32_t n_tokens = 0, n_seqs_unq = 1;
    const float * embd = nullptr;
    std::shared_ptr<std::vector<float>> data;
};
struct llama_memory_context_i { int n_kv = 1; bool apply() { return true; } };
struct llm_graph_result;
struct llm_graph_params {
    llama_ubatch ubatch; int n_kv; llm_graph_type gtype; uint32_t n_outputs; llm_graph_result * res;
};
struct llm_graph_result {
    int64_t max; ggml_context_ptr ctx; ggml_cgraph * gf = nullptr;
    ggml_tensor * in = nullptr, * out = nullptr; llm_graph_params params{};
    explicit llm_graph_result(int64_t n) : max(n) { reset(); }
    int64_t get_max_nodes() const { return max; }
    ggml_cgraph * get_gf() const { return gf; }
    void reset() {
        params = {}; in = out = nullptr;
        ctx.reset(ggml_init({ggml_tensor_overhead()*size_t(max) + ggml_graph_overhead_custom(max, false), nullptr, true}));
        gf = ggml_new_graph_custom(ctx.get(), max, false);
    }
    bool can_reuse(const llm_graph_params & p) {
        return params.ubatch.n_tokens == p.ubatch.n_tokens && params.n_outputs == p.n_outputs && (lie || params.n_kv == p.n_kv);
    }
    void set_inputs(const llama_ubatch * u) { ggml_backend_tensor_set(in, u->data->data(), 0, ggml_nbytes(in)); }
};
using llm_graph_result_ptr = std::unique_ptr<llm_graph_result>;
struct llama_model {
    ggml_tensor * weight, * state;
    bool no_alloc() const { return false; }
    ggml_cgraph * build_graph(const llm_graph_params & p) const {
        if (fail_build) return nullptr;
        auto * r = p.res; auto * c = r->ctx.get();
        r->params = p;
        r->in = ggml_new_tensor_2d(c, GGML_TYPE_F32, DIM, p.ubatch.n_tokens);
        ggml_set_input(r->in);
        auto * x = r->in;
        auto * past = ggml_view_2d(c, state, DIM, p.n_kv, state->nb[1], 0);
        for (int i = 0; i < LAYERS; ++i) {
            x = ggml_add(c, ggml_mul_mat(c, weight, x), ggml_scale(c, x, 0.5f));
            x = ggml_tanh(c, x);
        }
        auto * sum = ggml_mul_mat(c, past, x);                  // [n_kv, tokens]
        auto * next = ggml_tanh(c, ggml_add(c, past, ggml_repeat(c, ggml_view_1d(c, x, DIM, 0), past)));
        r->out = ggml_scale(c, sum, 1.25f);
        ggml_set_output(r->out);
        ggml_build_forward_expand(r->gf, r->out);
        ggml_build_forward_expand(r->gf, ggml_cpy(c, next, past));
        return r->gf;
    }
};
struct llama_context {
    llama_model model;
    struct { bool training = false, pipeline_parallel = false, embeddings = false; ggml_backend_sched_eval_callback cb_eval = nullptr; void * cb_eval_user_data = nullptr;
             void * ctx_state_src = nullptr; int ctx_type = 0; } mutable cparams;
    void * opt_ctx = nullptr; std::unique_ptr<int> moe_cache;
    struct { std::map<int, void *> samplers; } sampling;
    std::unique_ptr<std::map<int, float>> loras; struct { std::vector<float> v_embd; } cross;
    ggml_tensor * layer_inp_dev = nullptr, * h_nextn_dev = nullptr;
    bool supports_embd_row() const { return false; }
    bool graph_reuse_disable = false;
    uint32_t n_outputs = 0; int n_reused = 0;
    struct { size_t max_nodes; bool parallel = false, op_offload = false; } sched_params_cur{16384};
    ggml_backend_ptr cpu{ggml_backend_cpu_init()};
    std::vector<ggml_backend_t> backend_ptrs{cpu.get()};
    std::vector<ggml_backend_buffer_type_t> backend_buft{ggml_backend_get_default_buffer_type(cpu.get())};
    ggml_backend_sched_ptr sched;
    @DECLARE@
    std::array<llm_graph_result_ptr, 2> gf_res_prev;
    llm_graph_result * gf_res_prev_active = nullptr;
    ggml_context_ptr ctx; ggml_backend_buffer_ptr buf;

    llama_context() {
        for (auto & r : gf_res_prev) r = std::make_unique<llm_graph_result>(8192);
        sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), 1, 16384, false, false));
        ggml_backend_cpu_set_n_threads(cpu.get(), 1);
        ctx.reset(ggml_init({1u << 16, nullptr, true}));
        model.weight = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, DIM, DIM);
        model.state = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, DIM, 8);
        buf.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), cpu.get()));
        std::vector<float> w(DIM*DIM), s(DIM*8);
        for (size_t i = 0; i < w.size(); ++i) w[i] = float((i*37)%23)/40 - .25f;
        for (size_t i = 0; i < s.size(); ++i) s[i] = float((i*11)%17)/20 - .4f;
        ggml_backend_tensor_set(model.weight, w.data(), 0, w.size()*4);
        ggml_backend_tensor_set(model.state, s.data(), 0, s.size()*4);
    }
    static bool sched_copy_experts(ggml_backend_t, const ggml_tensor *, ggml_tensor *, ggml_cgraph *, void *) { return false; }
    llm_graph_result * get_gf_res_prev() { return gf_res_prev[n_outputs > 0].get(); }
    llm_graph_params graph_params(llm_graph_result * r, const llama_ubatch & u, const llama_memory_context_i * m, llm_graph_type g) const {
        return {u, m->n_kv, g, n_outputs, r};
    }
    ggml_status graph_compute(ggml_cgraph * gf, bool) { return ggml_backend_sched_graph_compute_async(sched.get(), gf); }
    llm_graph_result * process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret);

    std::vector<float> step(uint32_t tokens, int n_kv, uint32_t seed, llm_graph_type type = LLM_GRAPH_TYPE_DECODER, uint32_t seqs = 1) {
        llama_ubatch u; u.n_tokens = tokens; u.n_seqs_unq = seqs; n_outputs = tokens;
        u.data = std::make_shared<std::vector<float>>(tokens*DIM);
        std::minstd_rand rng(seed + 1);
        for (auto & x : *u.data) x = float(rng()%1000)/500 - 1;
        llama_memory_context_i m{n_kv}; ggml_status status;
        auto * r = process_ubatch(u, type, &m, status);
        if (!r) return {};
        auto * b = ggml_backend_sched_get_tensor_backend(sched.get(), r->out);
        REQUIRE(b == cpu.get());
        std::vector<float> out(ggml_nelements(r->out));
        ggml_backend_tensor_get_async(b, r->out, out.data(), 0, out.size()*4);
        ggml_backend_sched_synchronize(sched.get());
        return out;
    }
};
@DEFINE@
@PROCESS@
int main(int argc, char ** argv) {
    if (argc > 1) {  // CPU cost of a rebuild for a graph of about argv[1] nodes
        LAYERS = std::atoi(argv[1])/4;
        llama_context c;
        for (int i = 0; i < 12; ++i) c.step(1 + i%2, 4 + i/2%2, i);
        c.graph_slots_report("bench");
        return 0;
    }
    llama_context a, b;
    b.graph_reuse_disable = true;
    auto * main_sched = a.sched.get();
    std::minstd_rand rng(5);
    for (int i = 0; i < 1500; ++i) {
        uint32_t n = 1 + rng()%(i%7 ? 8 : 12);
        int kv = 1 + (i/200)%8;
        if (i%311 == 310) a.graph_slots_clear();
        auto x = a.step(n, kv, i), y = b.step(n, kv, i);
        REQUIRE(!x.empty() && x.size() == y.size() && !std::memcmp(x.data(), y.data(), x.size()*4));
        REQUIRE((a.graph_live != nullptr) == (n <= 8));
        REQUIRE(a.graph_main_sched() == main_sched);
    }
    REQUIRE(a.n_reused > 1000 && b.n_reused == 0 && b.graph_slots.empty());
    REQUIRE(a.graph_slots.size() <= mp_graph_max_slots && a.graph_stats.mismatches == 0);

    // The slot limit drops the least recently used shape and keeps working.
    for (int i = 0; i < 40; ++i) {
        const auto type = i%3 ? LLM_GRAPH_TYPE_DECODER : LLM_GRAPH_TYPE_DEFAULT;
        auto x = a.step(1 + i%8, 3, i, type), y = b.step(1 + i%8, 3, i, type);
        REQUIRE(x == y && a.graph_slots.size() <= mp_graph_max_slots);
    }
    REQUIRE(a.graph_stats.evictions > 0);

    // Cases outside the plain one never reach a cached graph.
    auto refused = [&](auto set, auto undo) {
        set(); auto x = a.step(2, 3, 9); REQUIRE(!a.graph_live); undo();
        REQUIRE(x == b.step(2, 3, 9));
    };
    refused([&] { a.sampling.samplers[0] = &a; }, [&] { a.sampling.samplers.clear(); });
    refused([&] { a.loras = std::make_unique<std::map<int, float>>(); (*a.loras)[1] = 1; }, [&] { a.loras.reset(); });
    refused([&] { a.moe_cache = std::make_unique<int>(1); }, [&] { a.moe_cache.reset(); });
    refused([&] { a.cparams.embeddings = true; }, [&] { a.cparams.embeddings = false; });
    refused([&] { a.h_nextn_dev = a.model.state; }, [&] { a.h_nextn_dev = nullptr; });
    REQUIRE(a.step(2, 3, 1, LLM_GRAPH_TYPE_ENCODER) == b.step(2, 3, 1) && !a.graph_live);
    REQUIRE(a.step(2, 3, 1, LLM_GRAPH_TYPE_DECODER, 2) == b.step(2, 3, 1) && !a.graph_live);

    // A failed build empties the cache and turns it off until the next reserve.
    fail_build = true; REQUIRE(a.step(5, 7, 1).empty()); fail_build = false;
    REQUIRE(a.graph_slots.empty() && a.graph_slots_off && a.sched.get() == main_sched);
    REQUIRE(a.step(5, 3, 2) == b.step(5, 3, 2) && a.graph_slots.empty());
    a.graph_slots_clear();
    REQUIRE(a.step(5, 3, 3) == b.step(5, 3, 3) && a.graph_live);

    if (mp_graph_audit) {  // A wrong reuse decision is caught and rebuilt.
        lie = true;
        auto x = a.step(5, 6, 4); lie = false;
        REQUIRE(a.graph_stats.mismatches == 1 && x == b.step(5, 6, 4));
    }
    a.graph_slots_clear();
    REQUIRE(a.sched.get() == main_sched);
    std::puts("ok");
}
"""


def raw():
    return {name: (SOURCE / name).read_text() for name in cache.HASHES}


def process(text):
    start = text.index("llm_graph_result * llama_context::process_ubatch(")
    return text[start:text.index("\n}\n", start) + 3]


@unittest.skipUnless((SOURCE / cache.CONTEXT).is_file(), "requires pinned b13044 source")
class SourceTest(unittest.TestCase):
    def test_scope(self):
        before = raw()
        self.assertEqual(cache.patch_sources(before, cache.CONTROL), before)
        for mode in cache.MODES:
            after = cache.patch_sources(before, mode)
            self.assertEqual(set(after), set(before))
            text = after[cache.CONTEXT]
            self.assertIn(f"mp_graph_audit      = {'true' if mode.endswith('Audit') else 'false'};", text)
            self.assertNotIn("@", cache.DEFINE.replace("@AUDIT@", "").replace("@TOKENS@", "")
                             .replace("@SLOTS@", "").replace("@BYTES@", ""))
            # reserve, graph_reserve, memory update, failed compute, destructor
            outside = text.replace(text[text.index("static constexpr bool     mp_graph_audit"):text.index("llm_graph_result * llama_context::process_ubatch(")], "")
            self.assertEqual(outside.count("graph_slots_clear();"), 5)
        with self.assertRaises(ValueError):
            cache.patch_sources(before, "other")

    def test_unexpected_source(self):
        text = raw()
        text[cache.CONTEXT] = text[cache.CONTEXT].replace("get_gf_res_prev()", "other()")
        with self.assertRaises(ValueError):
            cache.patch_sources(text, "graphCache")

    @unittest.skipUnless((RELEASE / "libggml-cpu.dylib").exists() and shutil.which("clang++"),
                         "requires b13044 CPU libraries")
    def test_schedulers(self):
        for mode in cache.MODES:
            patched = cache.patch_sources(raw(), mode)
            define = patched[cache.CONTEXT]
            start = define.index("static constexpr bool     mp_graph_audit")
            define = define[start:define.index("llm_graph_result * llama_context::process_ubatch(")]
            code = (HARNESS.replace("@DECLARE@", cache.DECLARE).replace("@DEFINE@", define)
                    .replace("@PROCESS@", process(patched[cache.CONTEXT])))
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "check.cpp"
                path.write_text(code)
                subprocess.run(["clang++", "-std=c++17", "-O1", "-g", "-fsanitize=address,undefined",
                    f"-I{SOURCE / 'ggml/include'}", path, "-L", RELEASE, "-lggml-base", "-lggml-cpu",
                    f"-Wl,-rpath,{RELEASE}", "-o", path.with_suffix("")], check=True)
                run = subprocess.run([path.with_suffix("")], capture_output=True, text=True)
                self.assertEqual((run.returncode, run.stdout), (0, "ok\n"), run.stderr[-3000:])
                self.assertEqual("MPTRACE GRAPHCACHE" in run.stderr, mode.endswith("Audit"))


class InstallTest(unittest.TestCase):
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lib = root / "control/packed"
            lib.mkdir(parents=True)
            for name in (*engine.LIBS, engine.WORKER):
                (lib / name).write_text(name)
            (lib / cache.LINK).rename(lib / cache.LIBRARY)
            (lib / cache.LINK).symlink_to(cache.LIBRARY)
            new = root / "new.dylib"
            new.write_text("new")
            note = lib / (engine.WORKER + ".json")
            old = {k: cache.backend.sha(lib / k) for k in (*engine.LIBS, engine.WORKER)}
            note.write_text(json.dumps({**old, engine.WORKER: "bad"}))
            with self.assertRaises(ValueError):
                cache.install(root / "control", new, root / "bad")
            self.assertFalse((root / "bad").exists())
            note.write_text(json.dumps(old))
            out = cache.install(root / "control", new, root / "out")
            manifest = json.loads((out / note.name).read_text())
            self.assertEqual(manifest, {k: cache.backend.sha(out / k) for k in old})
            self.assertEqual({k for k in old if manifest[k] != old[k]}, {cache.LINK})
            self.assertEqual((lib / cache.LINK).read_text(), cache.LINK)
            with self.assertRaises(FileExistsError):
                cache.install(root / "control", new, root / "out")

    def test_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / engine.WORKER).write_text("")
            (root / cache.LIBRARY).write_text("")
            (root / cache.LINK).symlink_to(cache.LIBRARY)
            table = {cache.LINK: {"_a", "_b"}, engine.WORKER: {"_a", "_other"}, "new": {"_a"}}
            with patch.object(cache, "symbols", lambda path, *_: table.get(path.name, set())):
                self.assertEqual(cache.check_exports(root, Path("new")), 1)
                table["new"] = {"_b"}
                with self.assertRaises(ValueError):
                    cache.check_exports(root, Path("new"))


if __name__ == "__main__":
    unittest.main()
