"""Opt-in worker that drafts with DFlash2. Native MTP stays in the same worker as default and fallback.

library(): libllama with two more changes on top of the output-free MTP replay:
  - layer inputs for a draft are what each layer's attention reads, not the mean of the streams
  - T_DRAFT_ROWS=n scores only the first n tokens of the draft's output head
worker(): the engine plus t_draft_plugin.h. Metal kernels come unchanged from the chosen parent build.
"""
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from metalport.gguf import backend, engine
from . import build_replay_prune as prune
from .build_moe import replace_once

DRAFT = "src/models/dflash.cpp"
DRAFT_SHA = "9f26474dd5b04cd12e235372c151f75bc791e55044d01dd2a580833f1bd890a0"

MEAN = """            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
"""
CUR = """        ggml_tensor * cur = attn_mix.cur;

        ggml_build_forward_expand(gf, cur);
"""
HEAD = "    auto * output = get_lm_head(*this, model);\n"


def patch_target(source):
    source = replace_once(source, MEAN, "")
    return replace_once(source, CUR, CUR + """
        // A draft reads what this layer's attention reads. Keep the node's own name.
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = cur;
        }
""")


def patch_draft(source):
    source = replace_once(source, HEAD, HEAD + """    if (const char * text = std::getenv("T_DRAFT_ROWS"); text && model.dflash_selector_hidden && !model.d2t) {
        const int64_t rows = std::atoi(text);
        if (rows > 0 && rows < output->ne[1]) {
            output = ggml_view_2d(ctx0, output, output->ne[0], rows, output->nb[1], 0);
        }
    }
""")
    return "#include <cstdlib>\n" + source


def library(source, out, jobs=10):
    """Compile the patched libllama once. Returns its path."""
    source, out = Path(source).resolve(), Path(out)
    if backend.sha(source / prune.SOURCE) != prune.SHA or backend.sha(source / DRAFT) != DRAFT_SHA:
        raise ValueError("Need b13044 sources")
    if out.exists():
        return out
    with TemporaryDirectory(dir=out.parent) as tmp:
        tree, dest = Path(tmp) / "source", Path(tmp) / "build"
        shutil.copytree(source, tree, ignore=shutil.ignore_patterns(".git", "build"))
        for name, change in ((prune.SOURCE, lambda s: patch_target(prune.patch(s))), (DRAFT, patch_draft)):
            (tree / name).write_text(change((tree / name).read_text()))
        subprocess.run(["cmake", "-S", tree, "-B", dest, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_METAL=ON",
                        "-DGGML_METAL_EMBED_LIBRARY=ON", "-DGGML_NATIVE=ON", "-DBUILD_SHARED_LIBS=ON", "-DCMAKE_SKIP_BUILD_RPATH=ON",
                        "-DGGML_CCACHE=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_UI=OFF",
                        "-DLLAMA_OPENSSL=OFF"], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["cmake", "--build", dest, "--target", "llama", "-j", str(jobs)], check=True, stdout=subprocess.DEVNULL)
        shutil.copy2(dest / "bin" / prune.LIB, out)
    return out


def worker_sources():
    folder = Path(engine.__file__).parent
    names = ("engine.cpp", "engine_plugins.h", "qwen4_mtp.h", "proposal_route.h", "chat_memory.h")
    src = {n: (folder / n).read_text() for n in names}
    src["t_draft_plugin.h"] = Path(__file__).with_name("t_draft_plugin.h").read_text()
    # Native drafts can stop early too. T_MTP_FLOOR=0 or unset keeps the original path.
    mtp = src["qwen4_mtp.h"]
    mtp = replace_once(mtp, "    int pending = -1;\n", """    int pending = -1;
    const float floor = std::getenv("T_MTP_FLOOR") ? std::stof(std::getenv("T_MTP_FLOOR")) : 0.f;
""")
    mtp = replace_once(mtp, "draft.init(m,cp,gpu);", "draft.init(m,cp,gpu && !(floor>0));")
    mtp = replace_once(mtp, "        const float * row = previous.data();\n", "        const float * row = previous.data();\n        double alive = 1;\n")
    mtp = replace_once(mtp, "            token = draft.choose(0,size);\n", """\
            token = draft.choose(0,size);
            if (floor>0) {
                const float * s = llama_get_logits_ith(draft.ctx.get(),0);
                double sum = 0;
                for (int j=0; j<size; ++j) if (s[j]-s[token] > -20.f) sum += std::exp(s[j]-s[token]);
                alive /= sum;
                if (alive<floor) break;
            }
""")
    src["qwen4_mtp.h"] = mtp
    text = src["engine_plugins.h"]
    text = replace_once(text, '#include "qwen4_mtp.h"', '#include "qwen4_mtp.h"\n#include "t_draft_plugin.h"')
    text = replace_once(text, '    check(name == Qwen4Mtp::name,"unknown plugin");', '    check(name == Qwen4Mtp::name || name == DFlash2::name || name == Duel::name,"unknown plugin");')
    text = replace_once(text, "    return nullptr;", "    if (name==DFlash2::name) return std::make_unique<DFlash2>(target,params);\n    if (name==Duel::name) return std::make_unique<Duel>(target,model,params,gpu);\n    return nullptr;")
    src["engine_plugins.h"] = text
    return src


def worker(source, parent, lib, dest):
    source, parent, dest = Path(source).resolve(), Path(parent), Path(dest)
    if any(backend.sha(source / k) != sha for k, sha in engine.HEADERS.items()):
        raise ValueError("Expected pinned b13044 headers")
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp)
        out = root / "worker/packed"
        shutil.copytree(parent / "packed", out, symlinks=True)
        shutil.copy2(lib, out / prune.LIB)
        if not (out / "libllama.1.dylib").samefile(out / prune.LIB):
            raise ValueError("Wrong llama library binding")
        for name, text in worker_sources().items():
            (root / name).write_text(text)
        exe = out / engine.WORKER
        subprocess.run(["clang++", "-O3", "-std=c++17", "-Wno-deprecated-declarations",
            *[f"-I{source / p}" for p in ("include", "common", "vendor", "vendor/sheredom", "ggml/include")],
            root / "engine.cpp", "-L", out, "-lllama-common", "-lllama", "-lggml", "-lggml-base", "-lggml-cpu",
            "-Wl,-rpath,@loader_path", "-o", exe], check=True)
        manifest = {k: backend.sha(out / k) for k in (*engine.LIBS, engine.WORKER)}
        (out / (engine.WORKER + ".json")).write_text(json.dumps(manifest, sort_keys=True))
        backend.check_binary(out, stock=False)
        (root / "worker").rename(dest)
    return dest
