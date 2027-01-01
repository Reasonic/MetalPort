// Answers without the processor in between: while the chip works on one round, the next is already sent. A round is one submission: a check,
// the choice of tokens (round.h), and whatever makes the next guesses. Here is only the order of things. Nothing knows a model.
#pragma once
#include "round.h"
#include <functional>

namespace core {

// What a round reads and writes. Checks: the whole one, then one for each chat. Lines: those of all chats, `each` rows for a chat.
struct Trip { Span checks, lines, records, next_checks, next_lines; };

struct Rounds {
    // check: leaves `scores`, with Encoder::checks set to the pass's. after: moves kept keys and values together, guesses, writes the next lines
    // behind each chat's first, and `rows` of its next Check, unless that is 0 (the answer is over). Both wait inside, not after their last step.
    using Part = std::function<void(Encoder &, const Trip &)>;
    struct Start { Wish wish; int left = 0; uint32_t token = 0, stored = 0; };      // token: the last one known. It is not stored yet
    static constexpr size_t RECORD = 256;       // from one chat's record to the next in Trip::records
    static constexpr int STEPS = 1536;          // of a check, at most
    static constexpr int SLOTS = 3, AHEAD = 2;  // AHEAD: rounds that are sent and not read. States with two places (Qwen4) allow no more

    Rounds(Engine & engine, int words, Span scores, Part check, Part after);
    ~Rounds();
    void walk(const std::vector<Start> & chats, int each);       // prepares the kernels of such a round, inside Engine::walk. Only when nothing is under way
    void begin(const std::vector<Start> & chats, int each);      // each: rows encoded for a chat. Waits for what is under way, sends nothing
    // Sends the next round, if fewer than AHEAD are under way and an answer may still go on. False: nothing was sent. Both parts are encoded in this call.
    // The chat may have `each` more tokens for every round under way than the last record says, so this one needs room for that and its own `each`.
    bool send();
    // Waits for the oldest round that was not read yet. Its records, one for each chat, until the next call. Null: nothing is under way.
    const Record * next();
    void halt(int chat);                        // nobody wants this answer any more. Up to two more rounds may still have tokens for it: throw them away
    void finish();                              // waits for all that was sent, and forgets it
    Trip coming() const { return {checks[sent%SLOTS], lines[sent%SLOTS], {}, {}, {}}; }      // between begin and the first send: what the first round will read. Each chat has one row, and may get more
    int under_way() const { return int(sent - read); }

    Chooser chooser;
private:
    Engine & engine;
    Span scores, wishes, chains, checks[SLOTS], lines[SLOTS], records[SLOTS];
    Part check, after;
    Span gates;                                 // Encoder::Gate: [slot][wanted, real][step][3]. A round that was sent before its last answer ended calculates no check
    id<MTLSharedEvent> event;
    std::vector<id<MTLCommandBuffer>> buffers;  // by slot
    int chats = 0, each = 0;
    bool going = false;                         // an answer may still go on, as far as read
    uint64_t sent = 0, read = 0;                // rounds since the program started
    Record last[CHATS];
    void encode(Encoder & e, const Trip & trip, const std::function<void()> & open);
};

}  // namespace core
