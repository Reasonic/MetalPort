// Qwen4 writes answers with its draft: a round is a check, the choice of tokens, the draft and the next guesses. As muse_draft/writer.h.
#pragma once
#include "../writer.h"
#include "draft.h"

namespace qwen4_draft {

struct Writer : core::Writer {
    Draft draft;
    bool same_luck = true;

    Writer(core::Engine & engine, core::Model & target, const std::string & draft_path);
    std::unique_ptr<core::Chat> chat(bool own = true) override;
    std::vector<core::Shelf> shelves() const override;
    void lend(core::Chat & chat, size_t shelf, core::Span table, const std::vector<id<MTLResource>> & blocks) override;
    void let_go(core::Chat & chat, const Gone & gone) override;
    void text(core::Chat & chat, int at, const int32_t * tokens, int count) override;
    int rows() const override { return PLACES; }
    bool drafts() const override { return true; }
protected:
    core::Follow follow(core::Chat & chat, int count, int more) override;
    void ready(const std::vector<Start> & list) override;
    void first(const std::vector<Start> & list) override;
    void hold(core::Encoder & e) override { hold(e, memories); }
    void guess(core::Encoder & e, const core::Trip & trip) override;
private:
    std::vector<Memory *> memories;
    void hold(core::Encoder & e, const std::vector<Memory *> & memories);
};

}  // namespace qwen4_draft
