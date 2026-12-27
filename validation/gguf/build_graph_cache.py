"""Keep one allocated graph per short batch shape. Only libllama is rebuilt.

b13044 keeps a single live graph, so every change of batch width rebuilds,
splits and allocates it again. Here a short batch gets its own graph and its
own scheduler, so no two live graphs ever share a compute buffer. While a
cached graph is in use its scheduler takes the place of the context's main
one, so every later reader of an output resolves it in the right scheduler.

Reuse is still decided by llama_graph_result::can_reuse. Anything outside the
plain single-sequence case, or any failure, takes the stock path.

graphControl is the unpatched library from the same compiler, for timing.
graphCacheAudit also rebuilds the graph on every hit and compares it with the
cached one, so its timings must never be reported.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from metalport.gguf import backend, engine
from .build_moe import replace_once

MODES = ("graphCache", "graphCacheAudit")
CONTROL = "graphControl"  # Unpatched, to separate compiler effects from the cache.
CONTEXT, HEADER = "src/llama-context.cpp", "src/llama-context.h"
HASHES = {
    CONTEXT: "f7e12c44b741b4e531a8ac190c288630cf37263287ad95359a8081e28ea715a6",
    HEADER: "488d128e6a9a033baa7b26191bfe141c3942cb0771c47b459e0969153aa78a03",
}
LIBRARY, LINK = "libllama.1.1.1.dylib", "libllama.1.dylib"
MAX_TOKENS, MAX_SLOTS, MAX_BYTES = 8, 10, 256 << 20

DECLARE = """
    // One graph with its own scheduler and compute buffer per short batch shape.
    // The live slot's scheduler sits in `sched`, and the slot holds the main one.
    struct graph_slot {
        uint32_t n_tokens  = 0;
        uint32_t n_outputs = 0;
        llm_graph_type gtype = LLM_GRAPH_TYPE_DEFAULT;
        llm_graph_result_ptr   res;
        ggml_backend_sched_ptr sched;
        uint64_t used  = 0;
        uint64_t print = 0; // audit only
        bool     ready = false;
    };

    std::vector<std::unique_ptr<graph_slot>> graph_slots;
    graph_slot * graph_live = nullptr;
    uint64_t graph_clock = 0;
    bool graph_slots_off = false;

    struct graph_slot_stats {
        uint64_t hits = 0, misses = 0, evictions = 0, mismatches = 0;
        int64_t  check_us = 0, build_us = 0, alloc_us = 0;
    } graph_stats;
    graph_slot graph_probe; // audit only

    bool   graph_slot_allowed(const llama_ubatch & ubatch, llm_graph_type gtype) const;
    void   graph_slot_select(graph_slot * slot);
    void   graph_slots_clear();
    size_t graph_slot_bytes(const graph_slot & slot, ggml_backend_t only = nullptr) const;
    ggml_backend_sched_t graph_main_sched() const { return graph_live ? graph_live->sched.get() : sched.get(); }
    void   graph_slot_init(graph_slot & slot);
    bool   graph_slot_matches(const graph_slot & slot, const llama_ubatch & ubatch, llm_graph_type gtype, const llama_memory_context_i * mctx);
    void   graph_slots_report(const char * event) const;
    llm_graph_result * graph_slot_get(const llama_ubatch & ubatch, llm_graph_type gtype, const llama_memory_context_i * mctx);
"""

DEFINE = r"""
static constexpr bool     mp_graph_audit      = @AUDIT@;
static constexpr uint32_t mp_graph_max_tokens = @TOKENS@;
static constexpr size_t   mp_graph_max_slots  = @SLOTS@;
static constexpr size_t   mp_graph_max_bytes  = @BYTES@;

// Shape, layout, operands and external addresses of a graph that has not been
// allocated yet. Tensors are numbered by first visit, never by their address.
static uint64_t mp_graph_print(ggml_cgraph * gf) {
    uint64_t hash = 1469598103934665603ull;
    const auto mix = [&](uint64_t x) { hash = (hash ^ x)*1099511628211ull; hash ^= hash >> 29; };
    std::unordered_map<const ggml_tensor *, uint64_t> ids;
    std::function<void(const ggml_tensor *)> visit = [&](const ggml_tensor * t) {
        if (!t) { mix(~0ull); return; }
        const auto found = ids.find(t);
        if (found != ids.end()) { mix(found->second); return; }
        const uint64_t id = ids.size() + 1;
        ids.emplace(t, id);
        mix(id); mix(t->op); mix(t->type); mix((uint32_t) t->flags);
        for (int i = 0; i < GGML_MAX_DIMS; ++i) { mix(t->ne[i]); mix(t->nb[i]); }
        for (size_t i = 0; i < sizeof(t->op_params)/sizeof(t->op_params[0]); ++i) { mix((uint32_t) t->op_params[i]); }
        mix((uint64_t) (uintptr_t) t->data);
        mix(t->view_offs);
        visit(t->view_src);
        for (int i = 0; i < GGML_MAX_SRC; ++i) { visit(t->src[i]); }
    };
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) { visit(ggml_graph_node(gf, i)); }
    return hash;
}

bool llama_context::graph_slot_allowed(const llama_ubatch & ubatch, llm_graph_type gtype) const {
    if (graph_reuse_disable || graph_slots_off || !ubatch.data || ubatch.n_seqs_unq != 1 ||
        ubatch.n_tokens == 0 || ubatch.n_tokens > mp_graph_max_tokens || ubatch.embd) {
        return false;
    }
    if (gtype != LLM_GRAPH_TYPE_DEFAULT && gtype != LLM_GRAPH_TYPE_DECODER && gtype != LLM_GRAPH_TYPE_DECODER_MTP) {
        return false;
    }
    // each of these adds state that a graph can hold outside its own reuse check
    return !model.no_alloc() && !opt_ctx && !cparams.training && !cparams.pipeline_parallel &&
        !cparams.cb_eval && !cparams.embeddings && !moe_cache && sampling.samplers.empty() &&
        (!loras || loras->empty()) && cross.v_embd.empty() &&
        !layer_inp_dev && !h_nextn_dev && !cparams.ctx_state_src && !supports_embd_row();
}

void llama_context::graph_slot_select(graph_slot * slot) {
    if (slot == graph_live) {
        return;
    }
    // not synchronize(): that would also close the timing of the batch being submitted
    ggml_backend_sched_synchronize(sched.get());
    if (graph_live) {
        std::swap(sched, graph_live->sched);
    }
    if (slot) {
        std::swap(sched, slot->sched);
    }
    graph_live = slot;
}

void llama_context::graph_slots_clear() {
    graph_slot_select(nullptr);
    if (mp_graph_audit && !graph_slots.empty()) {
        graph_slots_report("clear");
    }
    graph_slots.clear();
    graph_probe = {};
    graph_slots_off = false;
}

size_t llama_context::graph_slot_bytes(const graph_slot & slot, ggml_backend_t only) const {
    auto * s = &slot == graph_live ? sched.get() : slot.sched.get();
    size_t bytes = 0;
    for (auto * b : backend_ptrs) {
        if (s && (!only || only == b)) {
            bytes += ggml_backend_sched_get_buffer_size(s, b);
        }
    }
    return bytes;
}

void llama_context::graph_slot_init(graph_slot & slot) {
    slot.res = std::make_unique<llm_graph_result>(gf_res_prev[0]->get_max_nodes());
    slot.sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
        sched_params_cur.max_nodes, sched_params_cur.parallel, sched_params_cur.op_offload));
    ggml_backend_sched_set_copy_callback(slot.sched.get(), sched_copy_experts, this);
}

// Audit: a hit is right only if building now would give the same graph.
bool llama_context::graph_slot_matches(const graph_slot & slot, const llama_ubatch & ubatch, llm_graph_type gtype,
        const llama_memory_context_i * mctx) {
    if (!graph_probe.res) {
        graph_slot_init(graph_probe);
    }
    graph_probe.res->reset();
    ggml_backend_sched_reset(graph_probe.sched.get());
    std::swap(sched, graph_probe.sched);
    auto * gf = model.build_graph(graph_params(graph_probe.res.get(), ubatch, mctx, gtype));
    std::swap(sched, graph_probe.sched);
    return gf && mp_graph_print(gf) == slot.print;
}

void llama_context::graph_slots_report(const char * event) const {
    size_t bytes = 0;
    for (const auto & slot : graph_slots) {
        bytes += graph_slot_bytes(*slot);
    }
    const auto & s = graph_stats;
    std::fprintf(stderr, "MPTRACE GRAPHCACHE %s ctx=%d hits=%" PRIu64 " misses=%" PRIu64 " evictions=%" PRIu64
        " mismatches=%" PRIu64 " slots=%zu extra_bytes=%zu check_ms=%.3f build_ms=%.3f alloc_ms=%.3f\n",
        event, (int) cparams.ctx_type, s.hits, s.misses, s.evictions, s.mismatches, graph_slots.size(), bytes,
        s.check_us*1e-3, s.build_us*1e-3, s.alloc_us*1e-3);
}

// Returns a graph ready for set_inputs, or null to take the stock path.
llm_graph_result * llama_context::graph_slot_get(const llama_ubatch & ubatch, llm_graph_type gtype,
        const llama_memory_context_i * mctx) {
    if (!graph_slot_allowed(ubatch, gtype)) {
        return nullptr;
    }
    const int64_t t_check = mp_graph_audit ? ggml_time_us() : 0;
    graph_slot * slot = nullptr;
    for (auto & it : graph_slots) {
        if (it->n_tokens == ubatch.n_tokens && it->n_outputs == n_outputs && it->gtype == gtype) {
            slot = it.get();
        }
    }
    if (slot && slot->ready) {
        const bool same = slot->res->can_reuse(graph_params(slot->res.get(), ubatch, mctx, gtype));
        if (mp_graph_audit) {
            graph_stats.check_us += ggml_time_us() - t_check;
        }
        if (same && mp_graph_audit && !graph_slot_matches(*slot, ubatch, gtype, mctx)) {
            graph_stats.mismatches++;
            graph_slots_report("MISMATCH");
        } else if (same) {
            graph_slot_select(slot);
            slot->used = ++graph_clock;
            n_reused++;
            if (mp_graph_audit && ++graph_stats.hits % 256 == 0) {
                graph_slots_report("hits");
            }
            return slot->res.get();
        }
    }

    const auto evict = [&]() {
        size_t oldest = graph_slots.size();
        for (size_t i = 0; i < graph_slots.size(); ++i) {
            if (graph_slots[i].get() != slot && (oldest == graph_slots.size() || graph_slots[i]->used < graph_slots[oldest]->used)) {
                oldest = i;
            }
        }
        if (oldest == graph_slots.size()) {
            return false;
        }
        graph_stats.evictions++;
        graph_slots.erase(graph_slots.begin() + oldest);
        return true;
    };
    if (!slot) {
        // the slot being dropped may be live, so the main scheduler goes back first
        graph_slot_select(nullptr);
        while (graph_slots.size() >= mp_graph_max_slots && evict()) {}
        graph_slots.push_back(std::make_unique<graph_slot>());
        slot = graph_slots.back().get();
        slot->n_tokens  = ubatch.n_tokens;
        slot->n_outputs = n_outputs;
        slot->gtype     = gtype;
        graph_slot_init(*slot);
    }

    slot->ready = false;
    graph_slot_select(slot);
    slot->res->reset();
    ggml_backend_sched_reset(sched.get());

    const int64_t t_build = mp_graph_audit ? ggml_time_us() : 0;
    auto * gf = model.build_graph(graph_params(slot->res.get(), ubatch, mctx, gtype));
    const int64_t t_built = mp_graph_audit ? ggml_time_us() : 0;
    if (gf && mp_graph_audit) {
        slot->print = mp_graph_print(gf);
    }
    const int64_t t_alloc = mp_graph_audit ? ggml_time_us() : 0;
    bool ok = gf && ggml_backend_sched_alloc_graph(sched.get(), gf);
    if (mp_graph_audit) {
        graph_stats.misses++;
        graph_stats.build_us += t_built - t_build;
        graph_stats.alloc_us += ggml_time_us() - t_alloc;
    }

    // `slot` is live and every other slot was synchronized when it stopped being so
    size_t bytes = 0;
    for (const auto & it : graph_slots) {
        bytes += graph_slot_bytes(*it);
    }
    while (ok && bytes > mp_graph_max_bytes && evict()) {
        bytes = 0;
        for (const auto & it : graph_slots) {
            bytes += graph_slot_bytes(*it);
        }
    }
    if (!ok || bytes > mp_graph_max_bytes) {
        // too large or not allocatable: no more attempts until the next reserve
        graph_slots_clear();
        graph_slots_off = true;
        return nullptr;
    }
    if (mp_graph_audit) {
        std::fprintf(stderr, "MPTRACE GRAPHCACHE miss ctx=%d tokens=%u outputs=%d nodes=%d slot_bytes=%zu extra_bytes=%zu build_ms=%.3f alloc_ms=%.3f\n",
            (int) cparams.ctx_type, ubatch.n_tokens, (int) n_outputs, ggml_graph_n_nodes(gf), graph_slot_bytes(*slot), bytes,
            (t_built - t_build)*1e-3, (ggml_time_us() - t_alloc)*1e-3);
    }
    slot->used  = ++graph_clock;
    slot->ready = true;
    return slot->res.get();
}

"""


def patch_sources(raw, mode):
    if mode not in (*MODES, CONTROL):
        raise ValueError(mode)
    src = dict(raw)
    if mode == CONTROL:
        return src
    src[HEADER] = replace_once(src[HEADER], "    ggml_backend_sched_ptr sched;\n",
                               "    ggml_backend_sched_ptr sched;\n" + DECLARE)
    define = DEFINE
    for key, value in dict(AUDIT=str(mode.endswith("Audit")).lower(), TOKENS=MAX_TOKENS,
                           SLOTS=MAX_SLOTS, BYTES=MAX_BYTES).items():
        define = replace_once(define, f"@{key}@", str(value))
    cpp = replace_once(src[CONTEXT], "#include <cmath>\n", "#include <cmath>\n#include <cstdio>\n#include <functional>\n")

    def before(anchor, code):
        nonlocal cpp
        cpp = replace_once(cpp, anchor, code + anchor)

    before("llm_graph_result * llama_context::process_ubatch(", define.lstrip("\n"))
    cpp = replace_once(cpp, """\
    auto * res = get_gf_res_prev();
    auto * gf  = res->get_gf();
""", """\
    auto * res = graph_slot_get(ubatch, gtype, mctx);
    if (!res) {
    graph_slot_select(nullptr);
    res = get_gf_res_prev();
    auto * gf  = res->get_gf();
""")
    before("    // set the input data for the input tensors\n", "    }\n\n")
    before('        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\\n", __func__, status);\n',
           "        graph_slots_clear();\n")
    # Every event that drops the stock graph also drops all cached ones.
    cpp = replace_once(cpp, '    LLAMA_LOG_INFO("%s: reserving ...\\n", __func__);\n\n    synchronize();\n',
                       '    LLAMA_LOG_INFO("%s: reserving ...\\n", __func__);\n\n    synchronize();\n    graph_slots_clear();\n')
    before("        // reset the previous graph results to make sure that they won't be reused\n",
           "        graph_slots_clear();\n\n")
    before("    ggml_backend_sched_reset(sched.get());\n\n    // when the scheduler is reset, we cannot reuse old graphs",
           "    graph_slots_clear();\n")
    before("    // when training, ggml_opt allocates extra buffers through the scheduler,",
           "    graph_slots_clear();\n\n")
    cpp = replace_once(cpp, "            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);\n", """\
            ret[buft].compute += ggml_backend_sched_get_buffer_size(graph_main_sched(), backend);
            for (const auto & slot : graph_slots) {
                ret[buft].compute += graph_slot_bytes(*slot, backend);
            }
""")
    src[CONTEXT] = cpp
    return src


def symbols(path, *flags):
    out = subprocess.run(["nm", *flags, path], check=True, capture_output=True, text=True).stdout
    return {line.split()[-1] for line in out.splitlines() if line.strip()}


def check_exports(folder, library):
    """Every symbol the worker's files take from the old libllama must remain."""
    old = symbols(folder / LINK, "-gUj")
    new = symbols(library, "-gUj")
    used = set()
    for path in folder.iterdir():
        if path.is_file() and not path.is_symlink() and path.name != LIBRARY and (
                path.suffix == ".dylib" or path.name in (engine.WORKER, "llama-server")):
            used |= symbols(path, "-guj")
    missing = sorted((used & old) - new)
    if missing:
        raise ValueError(f"New libllama lacks {len(missing)} symbols, first {missing[0]}")
    return len(used & old)


def install(control, library, dest):
    """Copy a checked worker folder, replacing only libllama and its hash."""
    src, dest = Path(control) / "packed", Path(dest)
    names = (*engine.LIBS, engine.WORKER)
    manifest = json.loads((src / (engine.WORKER + ".json")).read_text())
    if manifest != {k: backend.sha(src / k) for k in names}:
        raise ValueError("Invalid source manifest")
    if not (src / LINK).samefile(src / LIBRARY):
        raise ValueError("Expected the b13044 libllama layout")
    if dest.exists():
        raise FileExistsError(dest)
    lib = dest / "packed"
    shutil.copytree(src, lib, symlinks=True)
    target = lib / LIBRARY
    if target.is_symlink():
        raise ValueError("Expected a regular libllama")
    target.unlink()
    shutil.copy2(library, target)
    manifest[LINK] = backend.sha(lib / LINK)
    (lib / (engine.WORKER + ".json")).write_text(json.dumps(manifest, sort_keys=True))
    return lib


def build(source, control, out, modes=MODES, jobs=4):
    source, out = Path(source).resolve(), Path(out).resolve()
    raw = {}
    for name, digest in {**HASHES, **engine.HEADERS}.items():
        if backend.sha(source / name) != digest:
            raise ValueError(f"Need the b13044 version of {name}")
        if name in HASHES:
            raw[name] = (source / name).read_text()
    if out.is_relative_to(source) or (control and out.is_relative_to(Path(control).resolve())):
        raise ValueError("Use a separate build directory")
    if control:
        backend.check_binary(Path(control) / "packed", stock=False)
    out.mkdir(parents=True, exist_ok=False)
    root, tree = out / "source", out / "build"
    shutil.copytree(source, root, ignore=shutil.ignore_patterns(".git", "build", "__pycache__"))
    subprocess.run(["cmake", "-S", root, "-B", tree, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_OSX_DEPLOYMENT_TARGET=13.3", "-DBUILD_SHARED_LIBS=ON", "-DGGML_METAL=ON",
        "-DGGML_METAL_EMBED_LIBRARY=ON", "-DGGML_NATIVE=ON", "-DGGML_CCACHE=OFF",
        "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON", "-DCMAKE_INSTALL_RPATH=@loader_path",
        "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_UI=OFF",
        "-DLLAMA_BUILD_WEBUI=OFF", "-DLLAMA_OPENSSL=OFF"], check=True)
    built = {}
    for mode in modes:
        for name, contents in patch_sources(raw, mode).items():
            (root / name).write_text(contents)
        subprocess.run(["cmake", "--build", tree, "--target", "llama", "-j", str(jobs)], check=True)
        library = out / f"{mode}.dylib"
        shutil.copy2((tree / "bin" / LINK).resolve(), library)
        if control:
            count = check_exports(Path(control) / "packed", library)
            install(control, library, out / mode)
            print(mode, "keeps", count, "used symbols")
        print(mode, backend.sha(library), flush=True)
        built[mode] = library
    return built


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--control", type=Path, help="folder holding packed/; omit to only compile")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=(*MODES, CONTROL), default=MODES)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    build(args.source, args.control, args.out, args.modes, args.jobs)


if __name__ == "__main__":
    main()
