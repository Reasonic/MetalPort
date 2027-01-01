// t_qwen4_rows CORE_FOLDER MODEL.gguf TOKENS...: how much a token's scores depend on how many rows are checked together, and how far that is from turning a word.
// Each TOKENS is a text's tokens as numbers. After a prompt it goes along the same tokens in checks of 1 row, then again, then 3, 8 and 12 rows, and 4 rows as the last of three chats. Every way begins with
// a prompt of its own, so that what the chat stores differs as well. All is compared with the checks of 1 row.
// A lead: how far the best word's score is before the second one. The word turns if the lead falls below 0.
// ROWS_PROMPT=128, ROWS_TOKENS=240 (a multiple of 24), ROWS_OUT=FILE: text, place, best word and lead for each token with 1 row, one a line, to compare two number formats
#include "../../../metalport/gguf/core/model.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>

using namespace core;
struct Group { const char * name; int rows, chats; };
struct Lead { int best, second; double lead; };
static Lead lead_of(const float * s, int words, int best = -1) {
    if (best < 0) best = int(std::max_element(s, s + words) - s);
    int second = best ? 0 : 1;
    for (int w = 0; w < words; ++w) if (w != best && s[w] > s[second]) second = w;
    return {best, second, double(s[best]) - s[second]};
}
int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    need(argc >= 4, "usage: t_qwen4_rows CORE_FOLDER MODEL.gguf TOKENS...");
    const int prompt = getenv("ROWS_PROMPT") ? atoi(getenv("ROWS_PROMPT")) : 128, count = getenv("ROWS_TOKENS") ? atoi(getenv("ROWS_TOKENS")) : 240;
    need(prompt > 0 && count > 0 && count%24 == 0, "ROWS_TOKENS has to be a multiple of 24");
    Engine engine({argv[1]});
    auto model = open_model(engine, argv[2], 1024, false);
    need(prompt + count + 16 <= 1024, "too many tokens");
    model->list();
    const int words = model->vocabulary();
    FILE * out = getenv("ROWS_OUT") ? fopen(getenv("ROWS_OUT"), "w") : nullptr;
    const Group ways[] = {{"1 row", 1, 1}, {"1 row again", 1, 1}, {"3 rows", 3, 1}, {"8 rows", 8, 1}, {"12 rows", 12, 1}, {"4 rows, last of 3 chats", 4, 3}};
    bool good = true;
    for (int a = 3; a < argc; ++a) {
        std::ifstream f(argv[a]);
        const std::vector<int32_t> text((std::istream_iterator<int32_t>(f)), {});
        need(int(text.size()) >= prompt + count + 48, "the text is too short");
        for (const int32_t t : text) need(t >= 0 && t < words, "no such token");
        std::vector<float> first(size_t(count)*size_t(words));
        std::vector<Lead> leads(static_cast<size_t>(count));
        printf("%s\n", argv[a]);
        for (const Group & way : ways) { @autoreleasepool {
            std::vector<std::unique_ptr<Chat>> chats;
            for (int c = 0; c < way.chats; ++c) { chats.push_back(model->chat()); model->read(*chats.back(), text.data() + 16*(way.chats - 1 - c), prompt); }        // the last one has the text from its beginning
            const bool is_first = &way == ways;
            double most = 0, moved = 0;
            int equal = 0, turned = 0;
            std::vector<double> change(static_cast<size_t>(count));
            for (int at = 0; at < count; at += way.rows) {
                std::vector<Part> parts;
                for (int c = 0; c < way.chats; ++c) parts.push_back({chats[size_t(c)].get(), text.data() + 16*(way.chats - 1 - c) + prompt + (c + 1 == way.chats ? at : 0), way.rows, true});
                const float * s = model->check(parts) + size_t(way.rows*(way.chats - 1))*size_t(words);
                for (int c = 0; c + 1 < way.chats; ++c) chats[size_t(c)]->take_back(way.rows);
                for (int r = 0; r < way.rows; ++r, s += words) {
                    const size_t t = size_t(at + r);
                    for (int w = 0; w < words; ++w) need(std::isfinite(s[w]), "a score is no number");
                    float * should = first.data() + t*size_t(words);
                    if (is_first) { memcpy(should, s, size_t(words)*4); leads[t] = lead_of(s, words); continue; }
                    equal += !memcmp(should, s, size_t(words)*4);
                    for (int w = 0; w < words; ++w) most = std::max(most, std::abs(double(s[w]) - should[w]));
                    const double now = lead_of(s, words, leads[t].best).lead;
                    change[t] = now - leads[t].lead; moved = std::max(moved, std::abs(change[t])); turned += now < 0;
                }
            }
            if (is_first) {
                std::vector<double> l; for (const Lead & x : leads) l.push_back(x.lead);
                std::sort(l.begin(), l.end());
                const auto below = [&](double v) { return int(std::lower_bound(l.begin(), l.end(), v) - l.begin()); };
                printf("  %d tokens with 1 row: smallest leads %.5f %.5f %.5f, middle %.3f. Below 0.1: %d, 0.01: %d, 0.001: %d\n", count, l[0], l[1], l[2], l[l.size()/2], below(0.1), below(0.01), below(0.001));
                if (out) for (int t = 0; t < count; ++t) fprintf(out, "%d %d %d %.9g\n", a - 3, prompt + t, leads[size_t(t)].best, leads[size_t(t)].lead);
                continue;
            }
            printf("  %-24s bit-equal %3d of %d, largest difference of a score %.2e, largest change of a lead %.2e, words turned %d\n", way.name, equal, count, most, moved, turned);
            if (way.rows == 1 && equal != count) good = false;              // the same work has to give the same bits
            for (int t = 0; t < count; ++t) if (leads[size_t(t)].lead <= moved && moved > 0)
                printf("      near: place %d, words %d and %d, lead %.2e, here changed by %+.2e\n", prompt + t, leads[size_t(t)].best, leads[size_t(t)].second, leads[size_t(t)].lead, change[size_t(t)]);
        } }
    }
    if (out) fclose(out);
    printf("%s\n", good ? "good" : "NOT GOOD");
    return good ? 0 : 1;
} }
