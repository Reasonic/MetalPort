// Qwen4's draft as the engine uses it: loads its weights, and adds its steps to somebody else's submission. As muse_draft/draft.h, where the calls are explained.
#pragma once
#include "../model.h"
#include "../qwen4_draft.h"
#include "../rounds.h"
#include "../muse_draft.h"
#include "../muse_draft/copy.h"
#include "chain.h"

namespace qwen4_draft {

using muse_draft::Copy;
struct Target { const Layer & start, & end; const core::Choice * table; core::Span scratch = {}; };         // scratch: room for a piece of a prompt behind the target's own steps. Without it, sets of ROWS
constexpr core::Shelf SHELF = {LAYERS*SHARE/BLOCK, WINDOW};
struct Memory : core::Chat::Extra {
    core::Span table;
    std::vector<id<MTLResource>> held;
    bool few = false;                           // Draft::look has chosen the first part of the vocabulary
    id<MTLBuffer> text = nil;                   // Learnt, then at COPY a Copy and the token of every position
    static constexpr size_t COPY = 256;
    Memory(core::Engine & engine, int room, bool own);
    Learnt & learnt() const { return *(Learnt *) text.contents; }
    Copy & copy() const { return *(Copy *) ((char *) text.contents + COPY); }
    uint32_t * tokens() const { return (uint32_t *) (&copy() + 1); }
};

struct Draft : core::Model {
    Span taken[TAKEN];
    Draft(core::Engine & engine, const std::string & path, int room, Target target, int rows = ROWS);

    void store(core::Encoder & e, const core::Places & check, const std::vector<Memory *> & chats, int skip = 0, const Span * from = nullptr);
    void guess(core::Encoder & e, const core::Trip & trip, int each, const std::vector<Memory *> & chats);
    void aim(core::Encoder & e, Span checks, Span lines, int each, const std::vector<Memory *> & chats);
    // Beside `store`, for a long prompt whose first rows it leaves out: zeros in front of token `from` of the chat, which is its first one. Nothing if another piece has that token
    void front(core::Encoder & e, const Memory & memory, int from);

    struct Luck { uint32_t cold = 0, seed[2] = {0, 0}; } luck[CHATS];
    ChainRule rule = {};                        // rows is set for each round. ms: what a round takes on this chip
    bool skip = true, copies = true;
    bool whole = true;                          // a piece of a prompt at once, if there is a way for it. false, for tests: in sets of ROWS
    // The vocabulary goes from common to rare. While the newest RECENT tokens of a chat have at most LOW of the rare part, its draft scores the first FIRST tokens only, until there
    // are more than HIGH. It changes guesses at most, as the check scores all. Asked for each round, with the tokens that the processor knows by then.
    static constexpr int FIRST = 98304, RECENT = 192, LOW = 1, HIGH = 3;
    enum { BY_TEXT, ALL, FEW } words_used = BY_TEXT;
    void look(Memory & chat, int stored) const;         // stored: the chat's text is known up to this place, which is its newest token
    Places places;                              // for tests
    std::function<void(const char * name, int layer, Span values)> seen;
    void pass(core::Encoder & e, int count, const Places & p);

private:
    static constexpr int STEPS = 256, TURNS = core::Rounds::SLOTS + 1;
    id<MTLBuffer> gates = nil;
    int turn = 0;
    Layer layers[LAYERS], end;
    Target target;
    const core::Choice * prompt, * fuse, * keys[LAYERS], * take, * start, * join[2*LAYERS + 1], * attention[LAYERS], * feed[LAYERS], * words, * pairs;
    void part(core::Encoder & e, const core::Choice * c, int rows, const core::Layer & l, const Places & p);
    void fresh(core::Encoder & e, int rows, const Places & p);

    std::unique_ptr<core::Chat> chat(bool) override { core::fail("a draft has no chats of its own"); }
    int vocabulary() const override { return TOKENS; }
    void encode(Pass &, const std::vector<core::Part> &, const core::Places &) override { core::fail("a draft has no check of its own"); }
    Span score_place() const override { return places.scores; }
};

}  // namespace qwen4_draft
