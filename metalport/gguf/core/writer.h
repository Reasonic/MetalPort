// A model writes answers: rounds of a check, the choice of tokens and the next guesses, each round one submission (rounds.h). This writer has no draft, so
// every round is one row for each chat. A draft's writer adds its guesses.
#pragma once
#include "model.h"
#include "rounds.h"

namespace core {

struct Writer {
    Model & target;
    Rounds rounds;

    Writer(Engine & engine, Model & target);
    virtual ~Writer() = default;
    virtual std::unique_ptr<Chat> chat(bool own = true) { return target.chat(own); }        // with the draft's memory too
    virtual std::vector<Shelf> shelves() const { return target.shelves; }                   // all that a chat needs, the draft's last
    // Blocks for the next submission, one table for each shelf. The chat is one of chat(false)
    virtual void lend(Chat & chat, size_t shelf, Span table, const std::vector<id<MTLResource>> & blocks);
    // The chat's list of blocks loses those that are gone: as long as it names one, its memory stays. The chip has to be through with them
    using Gone = std::function<bool(id<MTLResource>)>;
    virtual void let_go(Chat & chat, const Gone & gone) { std::erase_if(chat.held, gone); }
    virtual void text(Chat & chat, int at, const int32_t * tokens, int count) { target.text(chat, at, tokens, count); }       // tokens of the chat from place `at` on, for the draft and the model
    virtual int rows() const { return 1; }                                                  // of a chat in a round, the most that pay off
    virtual bool drafts() const { return false; }
    void walk();                                                // prepares the kernels of all rounds, and of what the draft does behind a prompt. The model prepares its own

    const float * read(Chat & chat, const int32_t * tokens, int count);                     // a prompt. Scores of its last token
    // A piece of a prompt without waiting, then target.finish(). more: tokens of the same prompt that come later. Chats that are writing go on afterwards
    // guesses: so many of these tokens, the last ones, are only guessed (Model::start)
    void start(Chat & chat, const int32_t * tokens, int count, int more = 0, int guesses = 0, bool scores = true);       // scores: as in Model::start

    struct Start { Chat * chat; Wish wish; int left; uint32_t token; };                     // token: the last one known, not stored yet. left: tokens still wanted
    void begin(const std::vector<Start> & chats, int each);     // each: rows a chat has in a check, at most ROWS together. Sends at most the first guesses
    // Sends the next round. False: two are under way, all answers are over, or a chat has no room for it
    bool send();
    const Record * next();                                      // waits for the oldest round: a record for each chat. Null: none is under way
    void halt(int chat) { rounds.halt(chat); }
protected:
    std::vector<Chat *> chats;                                  // those of the rounds
    int each = 0;
    virtual Follow follow(Chat &, int /*count*/, int /*more*/) { return {}; }               // the draft's steps behind a piece of a prompt
    virtual void ready(const std::vector<Start> &) {}           // before the rounds of these chats begin
    virtual void first(const std::vector<Start> &) { rounds.begun.signaledValue = rounds.starts; }     // behind that: sends the guesses for the first round, and signals that they are there
    virtual void hold(Encoder &) {}                             // at a round's start: the draft's memory, which kernels reach through addresses
    virtual void guess(Encoder & e, const Trip & trip);         // behind the choice. Without a draft there is nothing to put together and nothing to guess
private:
    std::vector<bool> over;
    std::vector<int> turns;                                     // of each chat's last check that counted. Chat::turn is that of the last one sent
};

}  // namespace core
