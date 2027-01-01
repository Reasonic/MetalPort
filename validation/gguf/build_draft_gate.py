"""Isolated workers for confidence-gated drafting. The Metal library is unchanged.

drafttrace verifies one token per cycle with rotating block widths, recording
the draft chain at every output position. It is diagnostic and never timed as
a request. draftgate stops drafting once the chance that the whole prefix
survives falls below request field draft_floor. Zero reproduces fixed depth.
"""
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from metalport.gguf import backend, engine, portable
from .build_moe import replace_once

MODES = ("drafttrace", "draftgate")


def sources(mode):
    if mode not in MODES:
        raise ValueError(mode)
    folder = Path(engine.__file__).parent
    cpp = (folder / "engine.cpp").read_text()
    header = (folder / "qwen4_mtp.h").read_text()
    gate = Path(__file__).with_name("draft_gate.h").read_text()
    cpp = replace_once(cpp, "struct Context {", gate + "\nstruct Context {")
    cpp = replace_once(cpp, "    virtual ~ProposalSource() = default;",
                       "    DraftGate gate;\n    virtual ~ProposalSource() = default;")
    header = replace_once(header, "        Ids guesses;\n", "        Ids guesses;\n        gate.begin();\n")
    header = replace_once(header, "            draft.submit(&token,pos+i,1,1,row,nullptr,dim);",
        "            auto step=Clock::now();\n            draft.submit(&token,pos+i,1,1,row,nullptr,dim);")
    header = replace_once(header, "            token = draft.choose(0,size);\n", """\
            const float * scores=llama_get_logits_ith(draft.ctx.get(),0);
            check(scores,"missing draft scores");
            float chance=0;
            token = mp_choose_draft(scores,size,chance);
            if (!gate.admit(token,chance,ms(step))) break;
""")
    cpp = replace_once(cpp, "    int proposed=0, accepted=0, rejected=0,", """\
    const float draft_floor=req.value("draft_floor",0.f);
    check(draft_floor>=0 && draft_floor<1,"invalid draft floor");
    source->gate.floor=draft_floor;
    int proposed=0, accepted=0, rejected=0,""")
    cpp = replace_once(cpp, '            {"draft_n",proposed}',
                       '            {"draft_floor",draft_floor},{"draft_n",proposed}')
    if mode == "draftgate":
        return cpp, header
    # Two consecutive cycles per width separate a graph change from a reuse.
    cpp = replace_once(cpp, "    while (!done) {", """\
    Json trace=Json::array();
    uint32_t order=12345;
    int block_width=1, last_width=0;
    while (!done) {""")
    cpp = replace_once(cpp, "        int k = int(guesses.size());", """\
        const Ids chain=guesses;
        if (cycles%2==0) {
            order=order*1664525u+1013904223u;
            block_width=1+int((order>>16)%uint32_t(depth+1));
        }
        guesses.resize(std::min(guesses.size(),size_t(block_width-1)));
        int k = int(guesses.size());""")
    cpp = replace_once(cpp, "        target_ms+=ms(t);", "        const double target_cycle=ms(t);\n        target_ms+=target_cycle;")
    # Keep one verified token per cycle so every position gets a chain.
    cpp = replace_once(cpp, "            if (next<0 || done) break;",
                       "            break;")
    cpp = replace_once(cpp, "            ++accepted;\n            if (retrieved) ++route.accepted;\n", "")
    cpp = replace_once(cpp, "            replay_ms+=ms(t);\n        }\n        pos+=kept;", """\
            replay_ms+=ms(t);
        }
        trace.push_back({{"pos",pos},{"width",k+1},{"changed",k+1!=last_width},{"target_ms",target_cycle},
                         {"chain",chain},{"chance",source->gate.chance},{"draft_ms",source->gate.times}});
        last_width=k+1;
        pos+=kept;""")
    cpp = replace_once(cpp, "    if (audit) result[\"scores_sha256\"]", "    result[\"trace\"]=trace;\n    if (audit) result[\"scores_sha256\"]")
    return cpp, header


def headers(mode):
    """The combined worker, mode "release", can draft from a separate GGUF. engine_plugins.h leaves that out where dflash2.h is missing."""
    return ("proposal_route.h", "engine_plugins.h", "chat_memory.h") + (("dflash2.h", "draft_depth.h", "repeated_text.h") if mode == "release" else ())


def build(source, control, dest, mode):
    source, dest = Path(source).resolve(), Path(dest)
    if any(backend.sha(source / k) != sha for k, sha in engine.HEADERS.items()):
        raise ValueError("Expected pinned b13044 headers")
    src = Path(control) / "packed"
    manifest = json.loads((src / (engine.WORKER + ".json")).read_text())
    if manifest != {k: backend.sha(src / k) for k in (*engine.LIBS, engine.WORKER)}:
        raise ValueError("Invalid source manifest")
    cpp, header = sources(mode)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp)
        lib = root / "worker/packed"
        shutil.copytree(src, lib, symlinks=True)
        backend.check_binary(lib, stock=False)
        exe = lib / engine.WORKER
        if exe.is_symlink():
            raise ValueError("Expected a regular worker")
        (root / "engine.cpp").write_text(cpp)
        (root / "qwen4_mtp.h").write_text(header)
        for name in headers(mode):
            shutil.copy2(Path(engine.__file__).with_name(name), root)
        subprocess.run(["clang++", "-O3", "-std=c++17", "-Wno-deprecated-declarations",
            *[f"-I{source / p}" for p in ("include", "common", "vendor", "vendor/sheredom", "ggml/include")],
            root / "engine.cpp", "-L", lib, "-lllama-common", "-lllama", "-lggml", "-lggml-base", "-lggml-cpu",
            "-Wl,-rpath,@loader_path", "-o", exe], check=True, env=portable.environment())
        manifest[engine.WORKER] = backend.sha(exe)
        (lib / (engine.WORKER + ".json")).write_text(json.dumps(manifest, sort_keys=True))
        (root / "worker").rename(dest)
