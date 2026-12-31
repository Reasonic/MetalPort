"""Build an isolated b13044 runtime for output-free Qwen4 draft cache updates."""

import argparse
from pathlib import Path
import shutil
import subprocess
from textwrap import indent

from .build_moe import replace_once
from . import backend, portable

SOURCE = "src/models/qwen4exp.cpp"
SHA = "5a7b41cc694ac1f5af1798f91f363c53f60e5a2d68e00552b107f19257a4a2a9"
LIB = "libllama.1.1.1.dylib"
STAGES = ("ffn", "attention", "cache", "all")

GUARD = r"""
    // The dedicated single-head draft driver uses zero-output replay to
    // update its own memory. Never skip a proposal, target, or embedding.
    int mp_stage = 0;
    if (n_outputs == 0 && n_tokens > 0 && ubatch.n_seqs == 1 && ubatch.token &&
        cparams.embeddings_nextn && cparams.embeddings_nextn_masked &&
        !cparams.embeddings && !cparams.embeddings_nextn_dev &&
        !cparams.embeddings_layer_inp_dev && h_nextn_dev == nullptr &&
        std::none_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(),
                     [](bool x) { return x; }) &&
        inp_kpool && hparams.dsv4_compress_ratios[il] > 0) {
        const char * mode = std::getenv("MP_DRAFT_REPLAY");
        if (mode && std::strcmp(mode, "all") == 0) mp_stage = 4;
        else if (mode && n_tokens >= 256) {
            if (std::strcmp(mode, "ffn") == 0) mp_stage = 1;
            if (std::strcmp(mode, "attention") == 0) mp_stage = 2;
            if (std::strcmp(mode, "cache") == 0) mp_stage = 3;
        }
    }
    if (mp_stage && std::getenv("MP_TRACE_VERIFY")) {
        std::fprintf(stderr, "MP_REPLAY_BUILD %d %lld %lld\n", mp_stage,
                     (long long) n_tokens, (long long) n_outputs);
    }
    ggml_tensor * inp_out_ids = mp_stage ? nullptr : build_inp_out_ids();
"""


def section(s, start, end):
    i = s.index(start)
    return s[i : s.index(end, i)]


def patch(source):
    # Reuse this revision's graph construction verbatim for persistent
    # writes, including the exact pooling order and cache rotations.
    selector = source[
        source.index("ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel(") :
    ]
    pools = section(
        selector,
        "    const llama_kv_cache_context * mctx_idx",
        "    ggml_tensor * pooled = kpool_cache.gather_pooled",
    )
    pools = replace_once(
        pools, "    const int64_t n_idx_h = hparams.indexer_n_head;\n", ""
    )
    pools = replace_once(
        pools, "    const int64_t n_pool  = inp_kpool->pool_cells->ne[0];\n", ""
    )
    layer = source[
        source.index("ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(") :
    ]
    projections = section(
        layer, "    ggml_tensor * Qcur_full", "    ggml_tensor * gate ="
    )
    query = section(
        projections, "    ggml_tensor * Qcur_full", "    ggml_tensor * Kcur ="
    )
    kv = projections[len(query) :] + section(
        layer, "    Vcur = ggml_reshape_3d", "    const float kq_scale"
    )
    kv = replace_once(kv, "    Qcur = build_rope(Qcur, inp_pos, il);\n", "")
    kv = replace_once(kv, '    cb(Qcur, "Qcur", il);\n', "")
    attn = source[
        source.index("ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(") :
    ]
    writes = section(
        attn, "    if (inp->self_k_rot[il])", "    ggml_tensor * q = q_cur;"
    )
    writes = replace_once(
        writes,
        "        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);\n",
        "",
    )
    writes = replace_once(writes, "    ggml_build_forward_expand(gf, q_cur);\n", "")
    writes = writes.replace("v_cur", "Vcur").replace("k_cur", "Kcur")
    branch = (
        """
    if (mp_stage >= 2) {
        const int64_t n_embd_head = hparams.n_embd_head_v();
        auto * inp = inp_hyb->get_attn();
        // set_input_kpool populates selection inputs even when attention is
        // omitted. The allocator checks growth of node sources, but not
        // standalone leaves. Keep these varying-size inputs as sources of
        // zero-copy views so the next microbatch gets enough space.
        for (auto * input : {inp_kpool->pool_cells, inp_kpool->pool_idxs,
                             inp_kpool->pool_mask, inp_kpool->tail_idxs}) {
            ggml_build_forward_expand(gf, ggml_reshape_1d(ctx0, input, ggml_nelements(input)));
        }
        {
"""
        + indent(pools, "        ")
        + """
        }
        if (mp_stage == 2) {
"""
        + indent(query, "        ")
        + """
            Qcur = build_rope(Qcur, inp_pos, il);
            if (inp->self_k_rot[il]) Qcur = llama_mul_mat_hadamard(ctx0, Qcur, inp->self_k_rot[il]);
            ggml_build_forward_expand(gf, Qcur);
        }
"""
        + indent(kv + writes, "    ")
        + """
        return;
    }
"""
    )
    # Move this constructor below the complete pool input type. The
    # original constructor accesses it only through opaque pointers.
    start = source.index("llama_model_qwen4exp::graph_mtp::graph_mtp(")
    end = source.index("std::pair<ggml_tensor *, ggml_tensor *>", start)
    body = replace_once(
        source[start:end], "    ggml_tensor * inp_out_ids = build_inp_out_ids();", GUARD
    )
    call = "    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);"
    body = replace_once(body, call, branch + call + "\n    if (mp_stage == 1) return;")
    return (
        "#include <cstdlib>\n#include <cstdio>\n#include <cstring>\n"
        + source[:start]
        + source[end:]
        + "\n"
        + body
    )


def build(source, base, out, jobs=4, more=None):
    """more: other files of llama.cpp, each with a function that changes its text."""
    source, base, out = map(Path.resolve, (source, base, out))
    if out.is_relative_to(source) or out.is_relative_to(base) or jobs < 1:
        raise ValueError("Use a fresh independent directory and positive job count")
    backend.check_binary(base, stock=False)
    if backend.sha(source / SOURCE) != SHA:
        raise ValueError("Need b13044 Qwen4 sources")
    out.mkdir(parents=True, exist_ok=False)
    tree = out / "source"
    shutil.copytree(source, tree, ignore=shutil.ignore_patterns(".git", "build"))
    target = tree / SOURCE
    target.write_text(patch(target.read_text()))
    for name, change in (more or {}).items():
        (tree / name).write_text(change((tree / name).read_text()))
    dest = out / "build"
    subprocess.run(
        [
            "cmake",
            "-S",
            tree,
            "-B",
            dest,
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DGGML_METAL=ON",
            "-DGGML_METAL_EMBED_LIBRARY=ON",
            "-DGGML_NATIVE=ON",
            "-DBUILD_SHARED_LIBS=ON",
            "-DCMAKE_SKIP_BUILD_RPATH=ON",
            "-DGGML_CCACHE=OFF",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_UI=OFF",
            "-DLLAMA_OPENSSL=OFF",
        ],
        check=True,
        env=portable.environment(),
    )
    subprocess.run(
        ["cmake", "--build", dest, "--target", "llama", "-j", str(jobs)],
        check=True,
        env=portable.environment(),
    )
    install(base, dest, out / "runtime")


def install(base, dest, runtime):
    shutil.copytree(base, runtime, symlinks=True, ignore=shutil.ignore_patterns(LIB))
    shutil.copy2(dest / "bin" / LIB, runtime / LIB)
    if not (runtime / "libllama.1.dylib").samefile(runtime / LIB):
        raise ValueError("Wrong llama library binding")
    print("llama", backend.sha(runtime / LIB))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "base", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--jobs", type=int, default=4)
    build(**vars(p.parse_args()))
