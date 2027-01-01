// The ways of Qwen4's experts. Kernels in experts.metal. Written for the M4 Max.
#include "../qwen4.h"
#include "../plain.h"
#include <algorithm>

namespace qwen4 { namespace {
using namespace core;

bool as_in_the_file(const core::Layer & l) {
    for (const char * n : {"ffn_gate_exps", "ffn_up_exps"}) if (l[n].type != "IQ4_XS") return false;
    for (const char * n : {"ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"}) if (l[n].type != "Q8_0") return false;
    for (const char * n : {"ffn_gate_inp", "ffn_gate_inp_shexp"}) if (l[n].type != "F32") return false;
    return l["ffn_down_exps"].type == "Q4_K";
}

// Four steps in a row. The shared expert runs beside the router and the choice.
const Register four({"qwen4.experts", "qwen4.experts.four", false, 1, 8, false, {}, {"experts_router", "experts_q8", "experts_q8_glu", "experts_choice", "experts_glu", "experts_down"},
    [](const Chip & c, const core::Layer & l) { return c.matrices && c.threadgroup >= 1024 && as_in_the_file(l); },
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
        Pieces piece{p.scratch};
        const Span logits = piece(rows*EXPERTS), gate = piece(rows), ids = piece(rows*CHOSEN), share = piece(rows*CHOSEN), middle = piece(rows*CHOSEN*INNER/2), both = piece(2*ROWS*INNER), shared = piece(rows*WIDTH);    // middle is FP16
        struct Q8 { uint32_t in, out, from, to; };
        const auto q8 = [&](const char * name, const char * function, const char * w, Span x, Span out, Q8 a) { e.step(name, function, {l[w].data, x, out}, groups(a.out/16), MTLSizeMake(256, 1, 1), a); };
        e.step("experts.router", "experts_router", {l["ffn_gate_inp"].data, l["ffn_gate_inp_shexp"].data, p.input, logits, gate}, groups(EXPERTS/4 + 1), MTLSizeMake(128, 1, 1));
        q8("experts.shared_gate", "experts_q8", "ffn_gate_shexp", p.input, both, {WIDTH, INNER, WIDTH, INNER});
        q8("experts.shared_up", "experts_q8", "ffn_up_shexp", p.input, both + size_t(ROWS)*INNER*4, {WIDTH, INNER, WIDTH, INNER});
        e.wait();
        e.step("experts.choice", "experts_choice", {logits, ids, share}, groups(rows), LANES);
        q8("experts.shared_down", "experts_q8_glu", "ffn_down_shexp", both, shared, {INNER, WIDTH, INNER, WIDTH});
        e.wait();
        e.step("experts.glu", "experts_glu", {l["ffn_gate_exps"].data, l["ffn_up_exps"].data, p.input, ids, middle}, groups(INNER/4, CHOSEN*rows), LANES);
        e.wait();
        e.step("experts.down", "experts_down", {l["ffn_down_exps"].data, middle, ids, share, shared, gate, p.owed}, groups(WIDTH/8), MTLSizeMake(size_t(32*std::min(32, CHOSEN*rows)), 1, 1));
    }), 3e-3});
} }
