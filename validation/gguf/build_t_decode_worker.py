"""Workers that pick tokens with vector instructions. The Metal library is unchanged.

fastpick: the ordinary worker. fastgate: the confidence-gated one. Choices are identical,
so every exact check still applies. To merge: replace the loop in Context::choose with
mp_pick from t_decode_pick.h.

pickmerge / gatemerge also hold the kept tokens after a check and send them with the first
draft step, one graph instead of two. The target still scores every row and picks every
token, so output cannot change, but the number of drafted tokens may differ slightly.
"""
from pathlib import Path

from metalport.gguf import engine
from . import build_draft_gate as gate
from .build_moe import replace_once

MODES = ("fastpick", "fastgate", "pickmerge", "gatemerge")
PICK = Path(__file__).with_name("t_decode_pick.h")
_gated = gate.sources


HOLD = """\
    // Kept tokens that the draft model has not read yet. Row i precedes token i.
    Ids held;
    std::vector<float> held_rows;
    int held_pos = 0;

    void flush() {
        if (held.empty()) return;
        draft.submit(held.data(),held_pos,int(held.size()),0,held_rows.data(),held_rows.data()+dim,dim);
        held.clear();
    }

"""


def merge(header):
    header = replace_once(header, "    void reset(bool enabled) override {\n", HOLD + "    void reset(bool enabled) override {\n        held.clear();\n")
    header = replace_once(header, "        size_t n=bytes.size()-dim*sizeof(float);\n        std::memcpy(bytes.data()+n",
                          "        flush();\n        size_t n=bytes.size()-dim*sizeof(float);\n        std::memcpy(bytes.data()+n")
    header = replace_once(header, "    bool load_checkpoint(const std::vector<uint8_t> & bytes,int pos) override {\n",
                          "    bool load_checkpoint(const std::vector<uint8_t> & bytes,int pos) override {\n        held.clear();\n")
    header = replace_once(header, "    double prefill(const Ids & input,int pos,int end) override {\n",
                          "    double prefill(const Ids & input,int pos,int end) override {\n        flush();\n")
    header = replace_once(header, "            draft.submit(&token,pos+i,1,1,row,nullptr,dim);", """\
            if (i==0 && !held.empty()) {
                check(held_pos+int(held.size())==pos, "held tokens out of order");
                held.push_back(token);
                draft.submit(held.data(),held_pos,int(held.size()),1,held_rows.data(),held_rows.data()+dim,dim);
                held.clear();
            } else draft.submit(&token,pos+i,1,1,row,nullptr,dim);""")
    for name in ("draft.choose(0,size)", "llama_get_logits_ith(draft.ctx.get(),0)"):
        header = header.replace(name, name.replace("0", "-1"))
    header = replace_once(header, "llama_get_embeddings_nextn_ith(draft.ctx.get(),0)", "llama_get_embeddings_nextn_ith(draft.ctx.get(),-1)")
    start = header.index("        } else {\n            if (pending>=0) draft.trim(pending);\n            replay(tokens,pos,count);")
    end = header.index("    }\n", header.index("llama_synchronize(draft.ctx.get());", start))
    return header[:start] + """\
        } else {
            if (pending>=0) draft.trim(pending);
            flush();
            const float * h = llama_get_embeddings_nextn(target.ctx.get());
            check(h && count>0, "missing target state");
            held.assign(tokens,tokens+count);
            held_pos=pos;
            held_rows.resize(size_t(count+1)*dim);
            std::copy_n(previous.data(),dim,held_rows.data());
            std::copy_n(h,size_t(count)*dim,held_rows.data()+dim);
            std::copy_n(h+(count-1)*dim,dim,previous.data());
        }
        pending=-1;
""" + header[end:]


def sources(mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode in ("fastgate", "gatemerge"):
        cpp, header = _gated("draftgate")
        header = replace_once(header, "mp_choose_draft(scores,size,chance)", "mp_pick(scores,size,chance)")
    else:
        folder = Path(engine.__file__).parent
        cpp, header = (folder / "engine.cpp").read_text(), (folder / "qwen4_mtp.h").read_text()
    if mode.endswith("merge"):
        header = merge(header)
    start = cpp.index("        float top = -INFINITY;\n        int best = -1;\n        for (int i = 0; i < vocab; ++i) {")
    end = cpp.index("        return best;\n", start) + len("        return best;\n")
    cpp = cpp[:start] + "        return mp_pick(logits, vocab);\n" + cpp[end:]
    # Includes come first so both the target and the draft can use it.
    pick = PICK.read_text().replace("#pragma once\n", "")
    return replace_once(cpp, "#include <unordered_map>\n", "#include <unordered_map>\n" + pick), header


def build(source, control, dest, mode):
    text = sources(mode)
    gate.sources = lambda _: text   # same compile and manifest steps as the gated worker
    try:
        gate.build(source, control, dest, mode)
    finally:
        gate.sources = _gated
