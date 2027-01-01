// Muse writes answers: the target, its draft and the rounds together. One submission is a check, the choice of tokens, the draft and the next guesses.
#pragma once
#include "draft.h"

namespace muse_draft {

struct Writer {
    core::Model & target;
    Draft draft;
    core::Rounds rounds;

    Writer(core::Engine & engine, core::Model & target, const std::string & draft_path);
    bool same_luck = true;                              // the draft adds the target's noise, if an answer is not greedy
    std::unique_ptr<core::Chat> chat();                 // with memory for the draft
    const float * read(core::Chat & chat, const int32_t * tokens, int count);        // a prompt. Scores of its last token

    struct Start { core::Chat * chat; core::Wish wish; int left; uint32_t token; };         // token: the last one known, not stored yet. left: tokens still wanted
    void begin(const std::vector<Start> & chats, int each);         // each: rows a chat has in a check, 8 or 16. Sends the first rounds
    // What the oldest round brought, a record for each chat, and sends the next. Null: all answers are over, or there is no room for a round more
    const core::Record * next();
    void halt(int chat) { rounds.halt(chat); }
private:
    std::vector<core::Chat *> chats;
    std::vector<Memory *> memories;
    std::vector<bool> over;
    int each = 0;
    void hold(core::Encoder & e);
    void send();
};

}  // namespace muse_draft
