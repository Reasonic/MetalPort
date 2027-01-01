"""Workers that compute long prompts in larger pieces. The Metal library is unchanged.

wide4: 4,096-token compute chunks instead of 2,048. The engine already submits prompts in pieces of up
to 4,096 tokens, so the submissions and the checkpoint positions stay the same.
wide8: submits and computes up to 8,192 tokens at a time. The last two boundaries (n-2052, n-4) stay.
join4: wide4 without the boundary at n-2052, so the end of a prompt is not cut into two half-size chunks.
The boundary at n-4, where the prompt cache saves its state, stays.
safe4: exactStack's own pieces (at most 2,048 tokens), but two neighbours of at least 512 tokens each run
as one. wide4 and join4 also merge small pieces, which exactStack computes with its small-batch kernels, and
then differ at lengths like 2,053 or 4,101. At 16K and 32K safe4 uses the same pieces as join4.
join4feed4 / join4feed4096 (and ...pick): join4, and the draft head reads only the last 4 or 4,096 prompt tokens.
For the other prompt pieces the target then skips the hidden rows, and with them most of its last layer.
The target still checks every token, so output cannot change. The accepted share of drafts can.
wide4pick / wide8pick / join4pick: the same, with the vector token pick of build_t_decode_worker (fastpick).
Larger chunks need larger work buffers. To merge: change n_ubatch (and n_batch) in engine.cpp.
"""
from pathlib import Path

from metalport.gguf import engine
from . import build_draft_gate as gate
from . import build_t_decode_worker as decode
from .build_moe import replace_once

MODES = ("wide4", "wide8", "wide4pick", "wide8pick", "join4", "join4pick", "safe4", "safe4pick", "join4feed4", "join4feed4096", "join4feed4pick", "join4feed4096pick")
_gated = gate.sources


def sources(mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode.endswith("pick"):
        cpp, header = decode.sources("fastpick")
    else:
        folder = Path(engine.__file__).parent
        cpp, header = (folder / "engine.cpp").read_text(), (folder / "qwen4_mtp.h").read_text()
    return patch(cpp, header, mode)


def patch(cpp, header, mode):
    """Change the chunk size in any worker whose engine.cpp still has these lines."""
    size = 8192 if mode.startswith("wide8") else 4096
    cpp = replace_once(cpp, "        cp.n_ubatch = 2048;\n", f"        cp.n_ubatch = {size};\n")
    if size != 4096:
        cpp = replace_once(cpp, "        cp.n_batch = 4096;\n", f"        cp.n_batch = {size};\n")
        cpp = replace_once(cpp, "std::min(n,i+4096)", f"std::min(n,i+{size})")
    if mode.startswith("join"):
        old = "stops = {2052,4};" if "stops = {2052,4};" in cpp else "for (int off: {2052,4})"
        cpp = replace_once(cpp, old, old.replace("2052,", ""))
    if mode.startswith("safe"):
        cpp = replace_once(cpp, "    std::vector<int> ends;\n    for (int i=0; i<n;) {\n", """    const int rows=int(llama_n_rs_seq(target.ctx.get())), keep=rows ? rows+1 : 0;
    std::vector<int> ends;
    for (int i=0; i<n;) {
""")
        cpp = replace_once(cpp, """        ends.push_back(end);
        i=end;
    }
""", """        // The pieces of a 2,048-token chunk size. llama.cpp never splits the last rollback tokens of a batch.
        const bool whole=rounded && stops.empty();      // fast mode without a cache: as few passes as possible
        for (int p=i; p<end; ends.push_back(p)) {
            p=std::min(end,p+(whole ? 4096 : 2048));
            if (end-p < keep) p = end > p ? end-keep : end;
        }
        i=end;
    }
    std::vector<int> merged;
    for (int j=0, from=0; j<int(ends.size()); ++j) {
        // One graph for two neighbours, unless one is small enough for the small-batch kernels.
        if (j+1<int(ends.size()) && ends[j]-from >= 512 && ends[j+1]-ends[j] >= 512) ++j;
        merged.push_back(from=ends[j]);
    }
    if (!rounded || !stops.empty()) ends.swap(merged);
""")
    if "feed" in mode:
        mark = "        target.submit(input.data()+pos,pos,end-pos,0);\n"
        keep = int(mode.partition("feed")[2].removesuffix("pick"))
        header = replace_once(header, mark, f"""        // Only the last {keep} prompt tokens feed the draft head.
        const bool feed = end > int(input.size())-{keep};
        llama_set_embeddings_nextn(ctx,feed,false);
        if (!feed) {{
            target.submit(input.data()+pos,pos,end-pos,0);
            return 0;
        }}
""" + mark)
    return cpp, header


def pieces(n, small=512, keep=4):
    """The piece ends of safe4 for a hybrid model, to check the worker against."""
    cuts = {x for x in (n - 2052, n - 4) if x > 0}
    old, i = [0], 0
    while i < n:
        end = min([n, i + 4096] + [x for x in cuts if x > i])
        while i < end:
            i = min(end, i + 2048)
            if 0 < end - i < keep:
                i = end - keep
            old.append(i)
    out, j = [], 1
    while j < len(old):
        if j + 1 < len(old) and min(old[j] - old[j-1], old[j+1] - old[j]) >= small:
            j += 1
        out.append(old[j])
        j += 1
    return out


def build(source, control, dest, mode):
    text = sources(mode)
    gate.sources = lambda _: text   # same compile and manifest steps as the gated worker
    try:
        gate.build(source, control, dest, mode)
    finally:
        gate.sources = _gated
