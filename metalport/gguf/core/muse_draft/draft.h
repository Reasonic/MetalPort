// Muse's draft as the engine uses it: loads its weights, and adds its steps to somebody else's submission.
#pragma once
#include "../model.h"
#include "../muse_draft.h"
#include "../rounds.h"

namespace muse_draft {

// What the draft uses of the target: its embedding, and its output table with the way that was chosen for it
struct Target { const muse::Layer & start, & end; const core::Choice * table; };

// What a chat keeps for the draft: a shelf more, in the same way as the target's, and its text (see Places::history)
constexpr core::Shelf SHELF = {LAYERS*SHARE/muse::BLOCK, WINDOW};
struct Memory : core::Chat::Extra {
    core::Span table;
    std::vector<id<MTLResource>> held;
    id<MTLBuffer> text = nil;
    Memory(core::Engine & engine, int room, bool own);
};

struct Draft : core::Model {
    Span taken[TAKEN];                          // places for the target's joins, in layers TAKEN_LAYERS. Room for `rows` rows each

    Draft(core::Engine & engine, const std::string & path, int room, Target target, int rows = ROWS);      // rows: the most of a check

    // All of them go into the caller's encoder, behind a target's check that has filled `taken`. They wait inside and behind their last step.
    // A check of text that nobody guessed: its rows go to the chats' memory, 16 at a time. Encoder::checks as in the check. skip: so many of each chat's first rows aren't needed.
    // from [TAKEN]: where the target's streams are, if not in `taken`
    void store(core::Encoder & e, const core::Places & check, const std::vector<Memory *> & chats, int skip = 0, const Span * from = nullptr);
    // A round, after the tokens were chosen: the rows that stay go to memory, and each chat gets its next guesses, up to `each` rows with the next token.
    // Leaves Encoder::checks at the next checks
    void guess(core::Encoder & e, const core::Trip & trip, int each, const std::vector<Memory *> & chats);
    // Only the guesses: for the first round after a prompt
    void aim(core::Encoder & e, Span checks, Span lines, int each, const std::vector<Memory *> & chats);
    // Beside `store`, for a long prompt whose first rows it leaves out: zeros in front of token `from` of the chat, which is its first one. Nothing if another piece has that token
    void front(core::Encoder & e, const Memory & memory, int from);

    // The small table of small.mm, made after the draft was opened: numbers as they stand in a file, asks FP16 [numbers][WIDTH], table Q4_K [TOKENS][columns].
    // Not while a round is under way. Another table may follow later. False: this chip has no way for it, then everything stays as it was
    bool small(const std::vector<uint8_t> & asks, int numbers, const std::vector<uint8_t> & table, int columns);

    struct Luck { uint32_t cold = 0, seed[2] = {0, 0}; } luck[core::CHATS];        // of each chat's Wish. cold 0: greedy
    bool skip = true;                           // no pass for a chat whose guesses were copied or whose answer is over: the chip decides
    bool copies = true;                         // guess from the text too
    Places places;                              // for tests
    std::function<void(const char * name, int layer, Span values)> seen;        // for tests: after the step that made them, which is not finished yet
    void pass(core::Encoder & e, int count, const Places & p);                  // one chat's pass with so many places. Encoder::chat is set

private:
    static constexpr int STEPS = 256, TURNS = core::Rounds::SLOTS + 1;          // steps of a pass, at most. Submissions with guesses that can be under way
    id<MTLBuffer> gates = nil;                  // Encoder::Gate: [turn][chat][wanted, real][step][3]
    int turn = 0;
    Layer layers[LAYERS], end;
    Target target;
    const core::Choice * fuse, * keys[LAYERS], * take, * start, * join[2*LAYERS + 1], * attention[LAYERS], * feed[LAYERS], * words, * pairs, * luck_way, * grow, * copy;
    void part(core::Encoder & e, const core::Choice * c, int rows, const core::Layer & l, const Places & p);
    void fresh(core::Encoder & e, int rows, const Places & p);

    std::unique_ptr<core::Chat> chat(bool) override { core::fail("a draft has no chats of its own"); }
    int vocabulary() const override { return TOKENS; }
    void encode(Pass &, const std::vector<core::Part> &, const core::Places &) override { core::fail("a draft has no check of its own"); }
    Span score_place() const override { return places.scores; }
};

}  // namespace muse_draft
