// The draft's feed-forward with weights of 3 bits (q3.even), for the matrix unit of an M5. Its weights are not the file's, which may only cost guesses, never change an answer.
#include "../muse_draft.h"
#include "../q3_even.h"
#include <cstdlib>
namespace {
using namespace core;
const Register added{{"draft.feed", "draft.feed.even", false, 1, ROWS, true, {{"ffn_gate", "q3.even"}, {"ffn_up", "q3.even"}, {"ffn_down", "q3.even"}}, {"muse_draft_even_open", "muse_draft_even_down"},
    [](const Chip & c, const Layer & l) { if (!getenv("CORE_EVEN")) return false;      // not before its gain in whole answers is at least twice its loss
        for (auto n : {"ffn_gate", "ffn_up", "ffn_down"}) if (l[n].type != "Q4_K") return false; return lanes_fit_even(c); },
    muse_draft::steps([](Encoder & e, const muse_draft::Layer & l, const muse_draft::Places & p, int) {
        e.step("draft.feed.open", "muse_draft_even_open", {l["ffn_gate"].data, l["ffn_up"].data, p.input16, p.factor, p.scratch}, muse::INNER/32, 256);
        e.wait();
        e.step("draft.feed.down", "muse_draft_even_down", {l["ffn_down"].data, p.scratch, p.owed}, muse::WIDTH/32, 256);
    }), /*error*/ .3}};
}
