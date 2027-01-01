"""Worker only: a request that drafts no longer makes llama.cpp plan its memory again.

The prompt needs the hidden rows of all tokens, the last piece and all checks only those of scored tokens. Each switch between the two
marks the target context for sched_reserve: a new scheduler, three worst-case graphs and new work buffers, twice per request, and the
134 MB row buffer is freed and allocated again. Here the public calls run once. After that the two flags are set directly. That is safe
because a graph is only reused if both flags are equal, and ggml's allocator grows a work buffer that is too small.
Same graphs, same tokens. To merge: this needs a public call in llama.cpp, or its private header as here (pinned b13044).

quickExact: on exact's exactAllRelease (freeze B). quickTile: on the release fastTileChain. The Metal libraries are taken as they are.
"""
import hashlib
from pathlib import Path

from . import build_draft_gate as gate
from . import build_t_decode_release as release
from . import build_t_exact_prompt as exact
from .build_moe import replace_once

MODES = {"quickExact": (exact, "exactAllRelease"), "quickTile": (release, "fastTileChain")}

OPEN = """#include "@SOURCE@/src/llama-context.h"
// The flags of a context are private. Naming a private member is allowed in an explicit instantiation.
llama_cparams & mp_flags(llama_context & ctx);
template <auto Member> struct MpOpen { friend llama_cparams & mp_flags(llama_context & ctx) { return ctx.*Member; } };
template struct MpOpen<&llama_context::cparams>;
"""


def worker_sources(source):
    cpp, header = release.worker_sources()
    cpp = replace_once(cpp, '#include "chat.h"\n', '#include "chat.h"\n' + OPEN.replace("@SOURCE@", str(source)))
    header = replace_once(header, "        llama_set_embeddings_nextn(target.ctx.get(),enabled,false);\n        rows =", """\
        if (enabled && ready) {   // the row buffer, if there is one, and the draft's link to it are still there
            rows = device;
            select(false);
            pending = -1;
            draft.clear();
            std::fill(previous.begin(),previous.end(),0.f);
            return;
        }
        ready = false;
        llama_set_embeddings_nextn(target.ctx.get(),enabled,false);
        rows =""")
    header = replace_once(header, "            rows = false;\n        }\n        pending = -1;\n", "            rows = false;\n        }\n        device = rows;\n        ready = enabled && quick_on();\n        pending = -1;\n")
    header = replace_once(header, "            llama_set_embeddings_nextn(ctx,true,true);\n", "            if (ready) select(true);\n            else llama_set_embeddings_nextn(ctx,true,true);\n")
    header = replace_once(header, "        llama_set_embeddings_nextn(target.ctx.get(),true,true);\n", "        if (ready) select(true);\n        else llama_set_embeddings_nextn(target.ctx.get(),true,true);\n")
    header = replace_once(header, "    void reset(bool enabled) override {\n", """\
    bool ready = false;   // only the flags change from here on
    bool device = false;  // the target writes the rows of a prompt to the GPU buffer
    static bool quick_on() { static const char * off = std::getenv("MP_M2_NO"); return !off || !std::strstr(off,"QUICK"); }
    // scored: hidden rows of scored tokens for the host. Otherwise of all tokens, into the GPU buffer if there is one.
    void select(bool scored) {
        auto & flags = mp_flags(*target.ctx);
        flags.embeddings_nextn_masked = scored;
        flags.embeddings_nextn_dev = device && !scored;
    }

    void reset(bool enabled) override {
""")
    return cpp, header


def place(rental, mode):
    parent, name = MODES[mode]
    base = parent.place(rental, name)
    tag = hashlib.sha256(Path(__file__).read_bytes() + base.name.encode()).hexdigest()[:8]
    dest = rental.root / f"build-{mode}-{tag}"
    if not dest.exists():
        text, keep = worker_sources((rental.root / "src").resolve()), gate.sources
        gate.sources = lambda _: text   # same compile and manifest steps
        try:
            gate.build(rental.root / "src", base, dest, mode)
        finally:
            gate.sources = keep
    return dest
