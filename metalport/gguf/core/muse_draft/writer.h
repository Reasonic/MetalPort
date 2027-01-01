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
    std::unique_ptr<core::Chat> chat(bool own = true);  // with the draft's memory too
    const float * read(core::Chat & chat, const int32_t * tokens, int count);        // a prompt. Scores of its last token
    // A piece of a prompt without waiting, then target.finish(). more: tokens of the same prompt that come later. Chats that are writing go on afterwards
    void start(core::Chat & chat, const int32_t * tokens, int count, int more = 0);

    struct Start { core::Chat * chat; core::Wish wish; int left; uint32_t token; };         // token: the last one known, not stored yet. left: tokens still wanted
    void begin(const std::vector<Start> & chats, int each);         // each: rows a chat has in a check, at most 16 together. Sends only the first guesses
    // Sends the next round. False: two are under way, all answers are over, or a chat has no room for it
    bool send();
    const core::Record * next();                                    // waits for the oldest round: a record for each chat. Null: none is under way
    void halt(int chat) { rounds.halt(chat); }
private:
    std::vector<core::Chat *> chats;
    std::vector<Memory *> memories;
    std::vector<bool> over;
    int each = 0;
    void hold(core::Encoder & e, const std::vector<Memory *> & memories);
};

}  // namespace muse_draft
