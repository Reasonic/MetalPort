// The ways of Qwen4's experts. Kernels in experts.metal. Written for the M4 Max.
#include "../qwen4.h"
#include "../plain.h"
#include <algorithm>
#include <vector>

namespace qwen4 { namespace {
using namespace core;

bool as_in_the_file(const core::Layer & l) {
    for (const char * n : {"ffn_gate_exps", "ffn_up_exps"}) if (l[n].type != "IQ4_XS") return false;
    for (const char * n : {"ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"}) if (l[n].type != "Q8_0") return false;
    for (const char * n : {"ffn_gate_inp", "ffn_gate_inp_shexp"}) if (l[n].type != "F32") return false;
    return l["ffn_down_exps"].type == "Q4_K";
}

// Four steps in a row. The shared expert runs beside the router and the choice. 9 to 16 rows are two sets of 8 side by side.
// Rows that were encoded but don't count (Check.rows of their chat) only get the shared expert.
// full: the chosen experts in FP32, for its error. Otherwise inputs, products and the values between the two steps are FP16.
core::Way way(const char * name, bool full, double error) {
    const char * glu = full ? "experts_glu_full" : "experts_glu_half", * down = full ? "experts_down_full" : "experts_down_half";
    return {"qwen4.experts", name, false, 1, ROWS, !full, {}, {"experts_router_few", "experts_router_tiles", "experts_q8", "experts_q8_glu", "experts_choice", glu, down},
    [](const Chip & c, const core::Layer & l) { return c.matrices && c.threadgroup >= 1024 && as_in_the_file(l); },
    steps([full, glu, down](Encoder & e, const Layer & l, const Places & p, int rows) {
        constexpr int SET = 8;
        const int all = std::min(rows, SET), places = all*CHOSEN;       // of a set
        struct Set { Span input, same, owed, chosen, logits, gate, list, share, middle, both, shared; uint32_t from, rows; };
        std::vector<Set> sets;
        Pieces piece{p.scratch};
        for (int from = 0; from < rows; from += SET) {
            const size_t at = size_t(from)*WIDTH;
            sets.push_back({p.input + at*4, full ? p.input + at*4 : p.input16 + at*2, p.owed + at*4, p.chosen + size_t(from)*CHOSEN*4, piece(all*EXPERTS), piece(all), piece(65*4), piece(places), piece(places*INNER), piece(2*SET*INNER), piece(all*WIDTH), uint32_t(from), uint32_t(std::min(rows - from, SET))});
        }
        struct Q8 { uint32_t in, out, from, to; };
        struct Asked { uint32_t from, rows, chats; };
        const auto q8 = [&](const char * name, const char * function, const char * w, Span x, Span out, Q8 a) { e.step(name, function, {l[w].data, x, out}, groups(a.out/16), MTLSizeMake(256, 1, 1), a); };
        for (const Set & s : sets) {
            const bool few = all <= 4;
            e.step("experts.router", few ? "experts_router_few" : "experts_router_tiles", {l["ffn_gate_inp"].data, l["ffn_gate_inp_shexp"].data, s.input, s.logits, s.gate}, groups(few ? EXPERTS/4 + 1 : EXPERTS/8 + 1), MTLSizeMake(few ? 128 : 256, 1, 1));
            q8("experts.shared_gate", "experts_q8", "ffn_gate_shexp", s.input, s.both, {WIDTH, INNER, WIDTH, INNER});
            q8("experts.shared_up", "experts_q8", "ffn_up_shexp", s.input, s.both + size_t(SET)*INNER*4, {WIDTH, INNER, WIDTH, INNER});
        }
        e.wait();
        for (const Set & s : sets) {
            e.step("experts.choice", "experts_choice", {s.logits, s.list, s.share, e.checks, s.chosen}, groups(1), MTLSizeMake(size_t(32*all), 1, 1), Asked{s.from, s.rows, uint32_t(p.chats)});
            q8("experts.shared_down", "experts_q8_glu", "ffn_down_shexp", s.both, s.shared, {INNER, WIDTH, INNER, WIDTH});
        }
        e.wait();
        for (const Set & s : sets) e.step("experts.glu", glu, {l["ffn_gate_exps"].data, l["ffn_up_exps"].data, s.same, s.list, s.middle}, groups(INNER/4, places), LANES);
        e.wait();
        for (const Set & s : sets) e.step("experts.down", down, {l["ffn_down_exps"].data, s.middle, s.list, s.share, s.shared, s.gate, s.owed}, groups(WIDTH/8), MTLSizeMake(size_t(32*std::min(12, places)), 1, 1));
    }), error};
}
const Register four(way("qwen4.experts.four", false, 3e-3)), full(way("qwen4.experts.full", true, 1e-4));
} }
