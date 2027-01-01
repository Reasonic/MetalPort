// t_qwen4_rows CORE_FOLDER MODEL.gguf PROMPT:TOKENS...: does a token get the same scores, bit for bit, however many rows are checked together, whatever is guessed, and whoever else is in the check?
// Each TOKENS is a text's tokens as numbers, PROMPT how many of them are read first. Then it goes along the next 240 tokens in the groups below. Only with the whole model: in 4 layers other bits hardly
// show, in 40 they turned 7 of 960 words. A prompt of more than 2,048 tokens belongs to it, as the attention chooses among the groups of tokens only from there on.
// If bits differ it says how far that is from turning a word. A lead: how far the best word's score is before the second one. The word turns if the lead falls below 0.
// ROWS_FIND=1: first, for the first text, which part is the first one with other bits
// ROWS_ANY=1: other bits are no error
// ROWS_OUT=FILE: text, place, best word and lead for each token with 1 row, one a line, to compare two number formats
#include "../../../metalport/gguf/core/model.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>

using namespace core;
// right: so many next tokens of the text go into a check and stay. encoded: its rows, those behind `right` have wrong tokens. counted: so many of them count (Check.rows), the others are only encoded
struct Group { const char * name; int right, encoded, counted, chats; };
static const Group GROUPS[] = {{"1 row", 1, 1, 1, 1}, {"1 row again", 1, 1, 1, 1}, {"2 rows", 2, 2, 2, 1}, {"3 rows", 3, 3, 3, 1}, {"4 rows", 4, 4, 4, 1}, {"5 rows", 5, 5, 5, 1}, {"8 rows", 8, 8, 8, 1}, {"12 rows", 12, 12, 12, 1}, {"16 rows", 16, 16, 16, 1},
    {"1 that counts of 8", 1, 8, 1, 1}, {"3 that count of 8", 3, 8, 3, 1}, {"5 that count of 8", 5, 8, 5, 1}, {"8 rows, 5 guessed wrong", 3, 8, 8, 1}, {"4 rows, last of 3 chats", 4, 4, 4, 3}, {"3 of 5, last of 3 chats", 3, 5, 3, 3}};
constexpr int COUNT = 240, OTHERS = 48;             // tokens, and those of the other chats' prompts
struct Lead { int best, second; double lead; };
static Lead lead_of(const float * s, int words, int best = -1) {
    if (best < 0) best = int(std::max_element(s, s + words) - s);
    int second = best ? 0 : 1;
    for (int w = 0; w < words; ++w) if (w != best && s[w] > s[second]) second = w;
    return {best, second, double(s[best]) - s[second]};
}
struct Kept { int stored = 0, turn = 0; std::vector<std::vector<char>> memory; };        // a chat right after its prompt
static std::unique_ptr<Chat> again(Model & model, const Kept & k, const std::vector<int32_t> & text) {
    auto chat = model.chat();
    chat->stored = k.stored; chat->turn = k.turn;            // its memory depends on them
    model.text(*chat, 0, text.data(), k.stored);
    const auto memory = chat->memory();
    need(memory.size() == k.memory.size(), "a chat's memory has other pieces");
    for (size_t i = 0; i < memory.size(); ++i) { need(memory[i].second == k.memory[i].size(), "a chat's memory has another size"); memcpy(memory[i].first, k.memory[i].data(), memory[i].second); }
    return chat;
}
struct Seen { std::string name; int layer, width; std::vector<float> v; };

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    need(argc >= 4, "usage: t_qwen4_rows CORE_FOLDER MODEL.gguf PROMPT:TOKENS...");
    Engine engine({argv[1]});
    auto model = open_model(engine, argv[2], 3072, false);
    model->list();
    const int words = model->vocabulary();
    FILE * out = getenv("ROWS_OUT") ? fopen(getenv("ROWS_OUT"), "w") : nullptr;
    const bool any = getenv("ROWS_ANY");
    int other = 0;                                  // tokens with other bits
    for (int a = 3; a < argc; ++a) {
        const char * name = strchr(argv[a], ':');
        need(name, "PROMPT:TOKENS");
        const int prompt = atoi(argv[a]);
        std::ifstream f(++name);
        const std::vector<int32_t> text((std::istream_iterator<int32_t>(f)), {});
        need(prompt > 0 && prompt + COUNT + 16 <= 3072 && int(text.size()) >= prompt + COUNT + 256, "the prompt's length, or the text is too short");
        for (const int32_t t : text) need(t >= 0 && t < words, "no such token");
        printf("%s behind %d tokens\n", name, prompt);
        Kept kept;
        auto reader = model->chat();
        model->read(*reader, text.data(), prompt);
        kept.stored = reader->stored; kept.turn = reader->turn;
        for (const auto & [p, n] : reader->memory()) kept.memory.emplace_back(p, p + n);
        reader.reset();

        if (getenv("ROWS_FIND") && a == 3) {
            std::vector<Seen> ones;
            const auto watch = [&](std::vector<Seen> & to) { return [&to](const char * n, int layer, const float * v, int width, int rows) {
                for (auto & s : to) if (s.name == n && s.layer == layer) { s.v.insert(s.v.end(), v, v + rows*width); return; }
                to.push_back({n, layer, width, std::vector<float>(v, v + rows*width)}); }; };
            auto chat = again(*model, kept, text);
            for (int r = 0; r < 16; ++r) { const auto w = watch(ones); model->watch = [&](const char * n, int l, const float * v, int width) { w(n, l, v, width, 1); }; model->check({{chat.get(), text.data() + prompt + r, 1, true}}); }
            for (const int rows : {2, 3, 4, 5, 8, 12, 16}) {
                std::vector<Seen> all;
                chat = again(*model, kept, text);
                const auto w = watch(all);
                model->watch = [&](const char * n, int l, const float * v, int width) { w(n, l, v, width, rows); };
                model->check({{chat.get(), text.data() + prompt, rows, true}});
                need(all.size() == ones.size(), "other parts with more rows");
                int different = 0; std::string first;
                for (size_t i = 0; i < all.size(); ++i) for (int r = 0; r < rows; ++r) {
                    const size_t from = size_t(r)*size_t(all[i].width);
                    need(all[i].name == ones[i].name && all[i].layer == ones[i].layer, "the parts come in another order");
                    if (!memcmp(&all[i].v[from], &ones[i].v[from], size_t(all[i].width)*4)) continue;
                    ++different;
                    if (first.empty()) first = all[i].name + " of layer " + std::to_string(all[i].layer) + ", row " + std::to_string(r);
                }
                printf("  find: %2d rows in one check against one by one: %d of %zu rows of %zu parts have other bits%s%s\n", rows, different, all.size()*size_t(rows), all.size(), different ? ", the first is " : "", first.c_str());
            }
            model->watch = nullptr;
        }

        std::vector<float> first(size_t(COUNT)*size_t(words));
        std::vector<Lead> leads(size_t(COUNT), Lead{});
        for (const Group & way : GROUPS) { @autoreleasepool {
            std::vector<std::unique_ptr<Chat>> chats;
            for (int c = 0; c + 1 < way.chats; ++c) { chats.push_back(model->chat()); model->read(*chats.back(), text.data() + 64 + 16*c, OTHERS); }
            chats.push_back(again(*model, kept, text));
            const bool is_first = &way == GROUPS;
            double most = 0, moved = 0;
            int equal = 0, turned = 0;
            std::vector<double> change(size_t(COUNT), 0.0);
            std::vector<int32_t> tokens(size_t(way.encoded));
            for (int at = 0; at < COUNT; at += way.right) {
                for (int r = 0; r < way.encoded; ++r) tokens[size_t(r)] = r < way.right ? text[size_t(prompt + at + r)] : (text[size_t(prompt + at + r)] + 1 + at)%words;
                std::vector<Part> parts;
                for (int c = 0; c + 1 < way.chats; ++c) parts.push_back({chats[size_t(c)].get(), text.data() + 64 + 16*c + OTHERS, way.encoded, true});
                parts.push_back({chats.back().get(), tokens.data(), way.encoded, true});
                model->only = way.counted < way.encoded ? way.counted : 0;
                const float * s = model->check(parts) + size_t(way.encoded*(way.chats - 1))*size_t(words);
                model->only = 0;
                for (int c = 0; c + 1 < way.chats; ++c) chats[size_t(c)]->take_back(way.encoded);
                chats.back()->take_back(way.encoded - way.right);
                for (int r = 0; r < way.right; ++r, s += words) {
                    const size_t t = size_t(at + r);
                    for (int w = 0; w < words; ++w) need(std::isfinite(s[w]), "a score is no number");
                    float * should = first.data() + t*size_t(words);
                    if (is_first) { memcpy(should, s, size_t(words)*4); leads[t] = lead_of(s, words); continue; }
                    if (!memcmp(should, s, size_t(words)*4)) { ++equal; continue; }
                    for (int w = 0; w < words; ++w) most = std::max(most, std::abs(double(s[w]) - should[w]));
                    const double now = lead_of(s, words, leads[t].best).lead;
                    change[t] = now - leads[t].lead; moved = std::max(moved, std::abs(change[t])); turned += now < 0;
                }
            }
            if (is_first) {
                std::vector<double> l; for (const Lead & x : leads) l.push_back(x.lead);
                std::sort(l.begin(), l.end());
                const auto below = [&](double v) { return int(std::lower_bound(l.begin(), l.end(), v) - l.begin()); };
                printf("  %d tokens with 1 row: smallest leads %.5f %.5f %.5f, middle %.3f. Below 0.1: %d, 0.01: %d, 0.001: %d\n", COUNT, l[0], l[1], l[2], l[l.size()/2], below(0.1), below(0.01), below(0.001));
                if (out) for (int t = 0; t < COUNT; ++t) fprintf(out, "%d %d %d %.9g\n", a - 3, prompt + t, leads[size_t(t)].best, leads[size_t(t)].lead);
                continue;
            }
            other += COUNT - equal;
            printf("  %-24s bit-equal %3d of %d", way.name, equal, COUNT);
            if (equal == COUNT) { printf("\n"); continue; }
            printf(", largest difference of a score %.2e, largest change of a lead %.2e, words turned %d\n", most, moved, turned);
            int shown = 0;
            for (int t = 0; t < COUNT; ++t) if (leads[size_t(t)].lead + change[size_t(t)] < 0 && ++shown <= 4)
                printf("      turned: place %d, words %d and %d, lead %.2e, changed by %+.2e\n", prompt + t, leads[size_t(t)].best, leads[size_t(t)].second, leads[size_t(t)].lead, change[size_t(t)]);
        } }
    }
    if (out) fclose(out);
    if (other) printf("%d tokens with other bits\n", other);
    const bool good = !other || any;
    printf("%s\n", good ? "good" : "NOT GOOD");
    return good ? 0 : 1;
} }
