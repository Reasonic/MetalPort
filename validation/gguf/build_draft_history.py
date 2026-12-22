"""Rebuild the b13044 draft driver for single-request, text-only history tests."""

import argparse
import shutil
import subprocess
from pathlib import Path

from . import backend
from .build_moe import replace_once

SPEC = "2aa4b3b954c9658b276a3e4476b167fc8643bfb49e45e36b251cf333ed681e8e"
LIB = "libllama-common.1.1.1.dylib"

# Restrict the experiment to the dedicated, unshared MTP catch-up decode.
# The launcher supplies a known prefix length for one fresh greedy request.
# Always capture pending_h for every target batch, even when no draft work
# remains in that batch. Its final row seeds the next token.
SKIP = """
        int mp_skip = 0;
        const char * mp_start = std::getenv("MP_DRAFT_START");
        if (mp_start && n_seq == 1 && !chain_heads && !is_mem_shared && batch_in.has_token() &&
            !batch_in.has_embd() && batch_in.tokens[0].seq_id == 0 &&
            llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) < 0) {
            char * end = nullptr;
            const long from = std::strtol(mp_start, &end, 10);
            if (end != mp_start && !*end && from > 0 && from < (long) llama_n_ctx(ctx_tgt)) {
                while (mp_skip < n_tokens) {
                    const auto & t = batch_in.tokens[mp_skip];
                    if (t.output || t.id == LLAMA_TOKEN_NULL || t.seq_id != 0 || t.pos[0] >= from) break;
                    ++mp_skip;
                }
                if (mp_skip && std::getenv("MP_TRACE_VERIFY")) {
                    std::fprintf(stderr, "MP_DRAFT_SKIP %d %d\\n", int(batch_in.tokens[0].pos[0]), mp_skip);
                }
            }
        }
"""


def patch(source):
    anchor = (
        "struct common_speculative_impl_draft_mtp : public common_speculative_impl {"
    )
    a = source.index(anchor)
    b = source.index("    void draft(", a)
    section = source[a:b]
    tag = "        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode"
    section = replace_once(section, tag, SKIP + tag)
    section = replace_once(
        section,
        "if (!is_mem_shared) {\n            batch.clear();",
        "if (!is_mem_shared && mp_skip < n_tokens) {\n            batch.clear();",
    )
    section = replace_once(
        section,
        "for (int k = 0; k < n_tokens; ++k) {\n                const auto & t = batch_in.tokens[k];",
        "for (int k = mp_skip; k < n_tokens; ++k) {\n                const auto & t = batch_in.tokens[k];",
    )
    return "#include <cstdlib>\n#include <cstdio>\n" + source[:a] + section + source[b:]


def build(source, server, out, jobs=3):
    source, server, out = [p.resolve() for p in (source, server, out)]
    if out.is_relative_to(source) or out.is_relative_to(server):
        raise ValueError("Use an independent build directory")
    backend.check_binary(server, stock=False)
    if backend.sha(source / "common/speculative.cpp") != SPEC:
        raise ValueError("Expected upstream b13044 draft driver")
    out.mkdir(parents=True, exist_ok=False)
    tree = out / "source"
    shutil.copytree(source, tree, ignore=shutil.ignore_patterns(".git", "build"))
    src = tree / "common/speculative.cpp"
    src.write_text(patch(src.read_text()))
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
            "-DLLAMA_BUILD_WEBUI=OFF",
            "-DLLAMA_OPENSSL=OFF",
        ],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", dest, "--target", "llama-common", "-j", str(jobs)],
        check=True,
    )
    binary = out / "history"
    shutil.copytree(server, binary, symlinks=True, ignore=shutil.ignore_patterns(LIB))
    shutil.copy2(dest / "bin" / LIB, binary / LIB)
    if not (binary / "libllama-common.1.dylib").samefile(binary / LIB):
        raise ValueError("Wrong draft library binding")
    print("llama-common", backend.sha(binary / LIB))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "server", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=3)
    build(**vars(parser.parse_args()))
