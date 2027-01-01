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
struct Shape { const char * name, * glu; bool half; int simds; bool probe = false; };      // simds: SIMD groups of a thread group in the last step
core::Way way(Shape s) {
    return {"qwen4.experts", s.name, false, 1, 8, s.half, {}, {"experts_router", "experts_q8", "experts_q8_glu", "experts_choice", s.glu, "experts_down_8", "experts_glu_read", "experts_down_read"},
    [](const Chip & c, const core::Layer & l) { return c.matrices && c.threadgroup >= 1024 && as_in_the_file(l); },
    steps([s](Encoder & e, const Layer & l, const Places & p, int rows) {
        Pieces piece{p.scratch};
        const Span logits = piece(rows*EXPERTS), gate = piece(rows), list = piece(65*4), share = piece(rows*CHOSEN), middle = piece(rows*CHOSEN*INNER/2), both = piece(2*ROWS*INNER), shared = piece(rows*WIDTH);      // middle is FP16
        struct Q8 { uint32_t in, out, from, to; };
        const auto q8 = [&](const char * name, const char * function, const char * w, Span x, Span out, Q8 a) { e.step(name, function, {l[w].data, x, out}, groups(a.out/16), MTLSizeMake(256, 1, 1), a); };
        e.step("experts.router", "experts_router", {l["ffn_gate_inp"].data, l["ffn_gate_inp_shexp"].data, p.input, logits, gate}, groups(EXPERTS/8 + 1), MTLSizeMake(256, 1, 1));
        q8("experts.shared_gate", "experts_q8", "ffn_gate_shexp", p.input, both, {WIDTH, INNER, WIDTH, INNER});
        q8("experts.shared_up", "experts_q8", "ffn_up_shexp", p.input, both + size_t(ROWS)*INNER*4, {WIDTH, INNER, WIDTH, INNER});
        e.wait();
        e.step("experts.choice", "experts_choice", {logits, list, share}, groups(1), MTLSizeMake(size_t(32*rows), 1, 1));
        q8("experts.shared_down", "experts_q8_glu", "ffn_down_shexp", both, shared, {INNER, WIDTH, INNER, WIDTH});
        e.wait();
        const MTLSize wide = MTLSizeMake(size_t(32*std::min(s.simds, CHOSEN*rows)), 1, 1);
        if (s.probe) { e.step("experts.read_glu", "experts_glu_read", {l["ffn_gate_exps"].data, l["ffn_up_exps"].data, list, middle}, groups(INNER/4, CHOSEN*rows), LANES); e.wait(); }
        e.step("experts.glu", s.glu, {l["ffn_gate_exps"].data, l["ffn_up_exps"].data, s.half ? p.input16 : p.input, list, middle}, groups(INNER/4, CHOSEN*rows), LANES);
        e.wait();
        if (s.probe) { e.step("experts.read_down", "experts_down_read", {l["ffn_down_exps"].data, list, p.owed}, groups(WIDTH/8), wide); e.wait(); }
        e.step("experts.down", "experts_down_8", {l["ffn_down_exps"].data, middle, list, share, shared, gate, p.owed}, groups(WIDTH/8), wide);
    }), 3e-3};
}
const Register half16(way({"qwen4.experts.half16", "experts_glu_4h", true, 16})), half12(way({"qwen4.experts.half12", "experts_glu_4h", true, 12})), half8(way({"qwen4.experts.half8", "experts_glu_4h", true, 8})),
    wide16(way({"qwen4.experts.wide16", "experts_glu_4", false, 16})), probe(way({"qwen4.experts.probe", "experts_glu_4h", true, 16, true}));
} }
