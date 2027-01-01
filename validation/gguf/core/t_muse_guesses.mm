// t_muse_guesses CORE_FOLDER TARGET.gguf DRAFT.gguf PROMPTS ANSWERS OUT [TOKENS]: how good the draft's guesses are behind every token of given answers.
// A changed draft writes the same answers in another number of rounds. Here all drafts are asked at the same places of the same answers, so few texts show a small difference.
// PROMPTS and ANSWERS: lines "name id id ..." (t_core_tokens). If there is no file ANSWERS, the engine writes the answers first, greedily, up to TOKENS (256), and keeps them there.
// OUT, for each text: "text NAME PROMPT_TOKENS", "tokens ..." (the answer), and for each number of rows "kept ROWS ...": after answer token 1, 2, ... how many tokens a round
// would keep, the target's own one included. Without guesses copied from the text.
// SMALL=file: the small table of that file is given to the draft after it was opened, as the engine does with one it made itself.
// ROWS=8,16: which rows. More than 16, up to 32: the tree is made on the processor, from a pass with 16 places. SOFTEN=0 or 1: the tree's rule for dear or cheap rows, otherwise the chip's. CORE_NO, CORE_ONLY: ways, as always. TEXTS=n: only the first n
#include "../../../metalport/gguf/core/muse_draft/writer.h"
#include "../../../metalport/gguf/core/muse_draft/grow.h"
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>

using namespace core;
using Text = std::pair<std::string, std::vector<int32_t>>;
static std::vector<Text> texts(const char * path) {
    std::vector<Text> out; std::ifstream f(path); std::string line; const int most = getenv("TEXTS") ? atoi(getenv("TEXTS")) : 1000;
    while (std::getline(f, line) && int(out.size()) < most) { std::istringstream s(line); out.emplace_back(); s >> out.back().first; for (int t; s >> t;) out.back().second.push_back(t); }
    return out;
}
static const char * bytes(const Span & s) { return (const char *) s.buffer.contents + s.at; }
static std::vector<int32_t> answer(muse_draft::Writer & w, const std::vector<int32_t> & prompt, int want, int rows) {
    auto chat = w.chat();
    const Wish wish = core::wish(w.target.vocabulary(), 0, 0, 1, 0, 1, {200001, 200008});
    std::vector<int32_t> out = {choose(w.read(*chat, prompt.data(), int(prompt.size())), wish, 0)};
    w.begin({{chat.get(), wish, want - 1, uint32_t(out[0])}}, rows);
    while (w.send()) {}
    while (const Record * r = w.next()) { out.insert(out.end(), r->tokens, r->tokens + r->kept); while (w.send()) {} }
    return out;
}

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 7) fail("usage: CORE_FOLDER TARGET DRAFT PROMPTS ANSWERS OUT [TOKENS]");
    Engine engine({argv[1]});
    auto target = open_model(engine, argv[2], 4096, false);
    muse_draft::Writer writer(engine, *target, argv[3]);
    auto & draft = writer.draft;
    draft.copies = draft.skip = false;
    if (const char * from = getenv("SMALL")) {
        File f(from);
        const auto & asks = f.tensors.at("small_asks.weight"), & table = f.tensors.at("small_table.weight");
        std::vector<uint8_t> a(asks.bytes), b(table.bytes);
        f.read(asks, a.data()); f.read(table, b.data());
        printf("small table brought later: %s\n", draft.small(a, int(asks.ne[1]), b, int(table.ne[0])) ? "yes" : "no way for it");
    }
    if (const char * s = getenv("SOFTEN")) draft.places.soften = atoi(s);
    std::vector<int> sizes;
    { std::istringstream s(getenv("ROWS") ? getenv("ROWS") : "8,16"); for (std::string n; std::getline(s, n, ',');) sizes.push_back(atoi(n.c_str())); }
    for (int n : sizes) need(n > 1 && n <= 32, "ROWS");
    const auto prompts = texts(argv[4]);
    need(!prompts.empty(), "no prompts");
    if (!std::ifstream(argv[5])) {
        std::ostringstream all;
        for (const auto & [name, prompt] : prompts) @autoreleasepool { all << name; for (int t : answer(writer, prompt, argc > 7 ? atoi(argv[7]) : 256, engine.chip.unit ? 16 : 8)) all << ' ' << t; all << '\n'; }
        std::ofstream(argv[5]) << all.str();
    }
    const auto answers = texts(argv[5]);
    need(answers.size() >= prompts.size(), "not as many answers as prompts");
    printf("%s, %s\n", engine.chip.device.name.UTF8String, draft.places.soften ? "rows are cheap" : "rows are dear");
    draft.list();
    FILE * out = fopen(argv[6], "w");
    need(out, "can't write OUT");
    constexpr int AT_ONCE = 8;                          // passes in a submission
    constexpr size_t SLOT = 1024;                       // two checks, then the lines
    id<MTLBuffer> memory = engine.room(AT_ONCE*SLOT);
    std::map<int, std::pair<long, long>> sums;          // rows -> tokens, rounds
    for (size_t t = 0; t < prompts.size(); ++t) @autoreleasepool {
        need(prompts[t].first == answers[t].first, "prompts and answers are in another order");
        std::vector<int32_t> all = prompts[t].second;
        const int from = int(all.size());
        all.insert(all.end(), answers[t].second.begin(), answers[t].second.end());
        const int count = int(all.size()) - 1;          // the last token has nothing behind it
        need(count <= muse_draft::WINDOW, "the draft's memory holds only the last tokens of a longer text");
        auto chat = writer.chat();
        writer.read(*chat, all.data(), count);
        auto * mine = static_cast<muse_draft::Memory *>(chat->extra.get());
        fprintf(out, "text %s %d\ntokens", prompts[t].first.c_str(), from);
        for (size_t i = size_t(from); i < all.size(); ++i) fprintf(out, " %d", all[i]);
        fprintf(out, "\n");
        printf("%-9s %4d tokens:", prompts[t].first.c_str(), count + 1 - from);
        for (int rows : sizes) {
            std::vector<int> kept;
            const bool ours = rows > ROWS;              // the tree is made here: then the pass's candidates are needed, one pass in a submission
            const int once = ours ? 1 : AT_ONCE;
            for (int at = from; at < count; at += once) @autoreleasepool {
                const int n = std::min(once, count - at);
                id<MTLCommandBuffer> cb = [engine.queue commandBuffer];
                Encoder e;
                e.engine = &engine;
                e.enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [e.enc waitForFence:engine.fence];
                for (id<MTLResource> r : mine->held) { [e.enc useResource:r usage:MTLResourceUsageRead]; e.held.push_back(r); }
                for (int k = 0; k < n; ++k) {
                    auto * check = (Check *) ((char *) memory.contents + size_t(k)*SLOT); auto * lines = (Line *) ((char *) check + 256);
                    check[0] = check[1] = {1, uint32_t(at + k), uint32_t(at + k), 0, 0, 1, 0, 0};
                    for (int r = 0; r < rows; ++r) lines[r] = {uint32_t(all[size_t(at + k)]), 0, uint32_t(r), 1u << r};
                    draft.aim(e, {memory, size_t(k)*SLOT}, {memory, size_t(k)*SLOT + 256}, std::min(rows, ROWS), {mine});
                }
                [e.enc updateFence:engine.fence];
                [e.enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (cb.error) fail("%s", cb.error.localizedDescription.UTF8String);
                Line big[32];
                if (ours) muse_draft::grow_tree((const int *) bytes(draft.places.ids), (const float *) bytes(draft.places.pairs), all[size_t(at)], {uint32_t(rows), uint32_t(ROWS), uint32_t(draft.places.soften)}, big);
                for (int k = 0; k < n; ++k) {
                    const auto * lines = ours ? big : (const Line *) ((char *) memory.contents + size_t(k)*SLOT + 256);
                    int row = 0, good = 1;
                    for (bool more = true; more && at + k + good < int(all.size());) {
                        more = false;
                        for (int r = row + 1; r < rows; ++r) if (int(lines[r].parent) == row && int(lines[r].token) == all[size_t(at + k + good)]) { row = r; ++good; more = true; break; }
                    }
                    kept.push_back(std::min(good, count - at - k));
                }
            }
            fprintf(out, "kept %d", rows);
            for (int k : kept) fprintf(out, " %d", k);
            fprintf(out, "\n");
            long rounds = 0;
            for (size_t i = 0; i < kept.size(); i += size_t(kept[i])) ++rounds;
            double mean = 0; for (int k : kept) mean += double(k)/double(kept.size());
            printf("  %2d rows %.2f a round, %.3f at any place", rows, double(kept.size())/double(rounds), mean);
            sums[rows].first += long(kept.size()); sums[rows].second += rounds;
        }
        printf("\n"); fflush(stdout);
    }
    for (auto & [rows, s] : sums) printf("%2d rows, all texts: %ld tokens in %ld rounds, %.3f a round\n", rows, s.first, s.second, double(s.first)/double(s.second));
    fclose(out);
    printf("finished\n");
} }
