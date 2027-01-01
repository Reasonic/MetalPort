// Our own engine against values of stock llama.cpp, and the time of its checks.
//   t_core MODEL REFERENCE          (files of t_core_values)
//   t_core                          compiles all kernels
// CORE_KERNELS=folder:folder (the first has core.metal), CORE_EXACT=1, CORE_REPEATS=20 (timed checks for each width), CORE_TIMES_ONLY=1, and for the times of steps or
// parts CORE_TRACE=1 or CORE_PARTS=1. CORE_LAYERS=1 prints all layers
// CORE_ALONG=1,2,4,8: the timed checks of these widths go along the text, each with the next tokens. Otherwise all repeat the same rows
// CORE_LOSSES=FILE: with CORE_ALONG, the loss of each token, one a line. CORE_ROUTES=FILE: the experts of each layer and row, as MP_ROUTES of t_qwen4_check. Then the times mean nothing
// CORE_REST=8: then the same widths again, each after so many seconds of rest. The first three checks of a width never count
// CORE_STATE=FILE: what the chat keeps of the prompt. If the file is missing, the prompt is read and the file written. So later tests don't read it again
#include "model.h"
#include <mach/mach.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

using namespace core;
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double footprint() {
    task_vm_info_data_t v; mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    return task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &v, &n) == KERN_SUCCESS ? double(v.phys_footprint)/1e9 : 0;
}
template<class T> static std::vector<T> whole(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) fail("cannot open %s", path.c_str());
    fseeko(f, 0, SEEK_END);
    std::vector<T> v(size_t(ftello(f))/sizeof(T));
    rewind(f);
    need(fread(v.data(), sizeof(T), v.size(), f) == v.size(), "reading a reference file failed");
    fclose(f);
    return v;
}
static double length(const float * a, const float * b, size_t n) { double s = 0; for (size_t i = 0; i < n; ++i) { const double d = double(a[i]) - (b ? b[i] : 0); s += d*d; } return std::sqrt(s); }
static uint64_t sum_of(const int32_t * t, int n) { uint64_t h = 14695981039346656037ull; for (int i = 0; i < n; ++i) h = (h ^ uint32_t(t[i]))*1099511628211ull; return h; }
struct State { char what[16]; uint64_t tokens, bytes; int32_t stored, turn; char ways[256]; };      // head of the file
static bool load_state(const char * path, Chat & chat, const int32_t * text, int prompt) {
    FILE * f = fopen(path, "rb");
    if (!f) return false;
    State s;
    need(fread(&s, sizeof s, 1, f) == 1 && !memcmp(s.what, "core state 1", 13), "this is no file with a chat's state");
    need(s.stored == prompt && s.tokens == sum_of(text, prompt), "the state belongs to another text");
    chat.stored = s.stored; chat.turn = s.turn;
    uint64_t all = 0;
    for (const auto & [p, n] : chat.memory()) { need(fread(p, 1, n, f) == n, "the state is too short"); all += n; }
    need(all == s.bytes && fgetc(f) == EOF, "the state has another size");
    fclose(f);
    printf("prompt of %d tokens from a file of %.0f MB, read by%s\n", prompt, double(all)/1e6, s.ways);
    return true;
}
static void save_state(const std::string & path, const Chat & chat, const int32_t * text, const std::string & ways) {
    State s = {"core state 1", sum_of(text, chat.stored), 0, chat.stored, chat.turn, {}};
    snprintf(s.ways, sizeof s.ways, "%s", ways.c_str());
    for (const auto & [p, n] : chat.memory()) s.bytes += n;
    FILE * f = fopen((path + ".new").c_str(), "wb");
    bool ok = f && fwrite(&s, sizeof s, 1, f) == 1;
    for (const auto & [p, n] : chat.memory()) ok = ok && fwrite(p, 1, n, f) == n;
    need(ok && !fclose(f) && !rename((path + ".new").c_str(), path.c_str()), "writing the state failed");
    printf("state written, %.0f MB\n", double(s.bytes)/1e6);
}
struct Far { double kl = 0, most = 0; int same = 0, equal = 0, rows = 0; };
static void compare(const float * is, const float * should, size_t n, Far & f) {
    const double a = *std::max_element(should, should + n), b = *std::max_element(is, is + n);
    double as = 0, bs = 0, kl = 0, most = 0;
    for (size_t i = 0; i < n; ++i) { as += std::exp(should[i] - a); bs += std::exp(is[i] - b); }
    for (size_t i = 0; i < n; ++i) {
        const double p = should[i] - a - std::log(as), q = is[i] - b - std::log(bs);
        kl += std::exp(p)*(p - q); most = std::max(most, std::abs(double(should[i]) - is[i]));
    }
    f.kl = std::isfinite(kl) ? std::max(f.kl, kl) : 1e9; f.most = std::max(f.most, most); ++f.rows;
    f.same += std::max_element(is, is + n) - is == std::max_element(should, should + n) - should;
    f.equal += !memcmp(is, should, n*4);
}

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    need(argc == 3 || argc == 1, "usage: t_core MODEL REFERENCE");
    std::vector<std::string> folders;
    for (std::string all = getenv("CORE_KERNELS") ? getenv("CORE_KERNELS") : ""; !all.empty();) { const auto at = all.find(':'); folders.push_back(all.substr(0, at)); all = at == std::string::npos ? "" : all.substr(at + 1); }
    if (argc == 1) {                        // only compiles the kernels
        Engine engine(folders);
        for (const auto & [name, library] : engine.where) { const auto p = engine.pipeline(name, 8); printf("%s, up to %d threads\n", name.c_str(), int(p.maxTotalThreadsPerThreadgroup)); }
        for (const auto & w : ways()) if (!engine.has(w)) fail("%s has no kernels", w.name);
        return 0;
    }
    const std::string reference = argv[2];
    const auto tokens = whole<int32_t>(reference + ".tokens");
    const int prompt = tokens[0], widths = tokens[1];
    const int32_t * text = tokens.data() + 2 + widths;
    bool good = true;
    Engine engine(folders);
    double began = now();
    auto model = open_model(engine, argv[1], getenv("CORE_ROOM") ? atoi(getenv("CORE_ROOM")) : 4096, getenv("CORE_EXACT"));
    printf("loaded in %.1f s, %.2f GB of weights and places, footprint %.2f GB\n", (now() - began)/1e3, double(model->resident)/1e9, footprint());
    model->list();
    const size_t words = size_t(model->vocabulary());
    auto chat = model->chat();
    const char * state = getenv("CORE_STATE");
    if (!state || !load_state(state, *chat, text, prompt)) {
        began = now();
        model->read(*chat, text, prompt);
        printf("prompt of %d tokens in pieces of %d rows: %.2f s\n", prompt, model->most, (now() - began)/1e3);
        if (state) save_state(state, *chat, text, model->used(model->most));
    }
    const bool all_layers = getenv("CORE_LAYERS");

    const bool times_only = getenv("CORE_TIMES_ONLY");
    if (!times_only && !engine.trace) {
        const auto scores = whole<float>(reference + ".scores");
        const auto values = whole<char>(reference + ".values");
        struct Record { const float * v; int rows, width; };
        size_t at_score = 0, at_value = 0;
        int at = prompt;
        for (int w = 0; w < widths; ++w) {
            const int rows = tokens[size_t(2 + w)];
            std::map<std::pair<std::string, int>, Record> record;           // of this width's first check
            while (at_value < values.size()) {
                const char * p = values.data() + at_value;
                const auto * s = (const int32_t *) (p + 24);
                const std::pair<std::string, int> key{p, s[0]};
                if (record.count(key)) break;
                record[key] = {(const float *) (p + 40), s[1], s[2]};
                at_value += 40 + size_t(s[1])*size_t(s[2])*4;
            }
            std::map<std::string, std::string> line;
            std::map<std::string, double> worst;
            Far far;
            for (int check = 0; check < 3; ++check, at += rows) {
                if (!check) model->watch = [&](const char * name, int layer, const float * v, int width) {
                    if (!strcmp(name, "experts")) return;           // which experts a row took are whole numbers, and the reference doesn't have them
                    auto it = record.find({name, layer});
                    if (it == record.end() || it->second.width != width || it->second.rows != rows) fail("no such values in the reference: %s of layer %d", name, layer);
                    double most = 0;
                    int worst_row = 0;
                    for (int r = 0; r < rows; ++r) { const float * should = it->second.v + r*width; const double e = length(v + r*width, should, size_t(width))/length(should, nullptr, size_t(width)); if (!(e <= most)) { most = std::isfinite(e) ? e : 1e9; worst_row = r; } }
                    if (all_layers || layer < 4 || layer%8 == 7 || layer == 51 || most > 0.05) { char text[40]; snprintf(text, sizeof text, " %d:%.1e@%d", layer, most, worst_row); line[name] += text; }
                    worst[name] = std::max(worst[name], most);
                };
                const float * s = model->check({{chat.get(), text + at, rows, true}});
                model->watch = nullptr;
                for (int r = 0; r < rows; ++r, at_score += words) { need(at_score + words <= scores.size(), "the file of scores is too short"); compare(s + size_t(r)*words, scores.data() + at_score, words, far); }
            }
            printf("%2d rows: same best token %d of %d, bit-equal %d, largest KL %.2e, largest difference of a score %.4f\n", rows, far.same, far.rows, far.equal, far.kl, far.most);
            for (const auto & [name, text] : line) printf("    %-12s largest %.1e  by layer@row%s\n", name.c_str(), worst[name], text.c_str());
            if (far.kl > 1e-2) good = false;
        }
        // Rows that were taken back, a repeated check, and two chats in one check have to change nothing
        auto take = [&](const float * s, int rows) { return std::vector<float>(s, s + size_t(rows)*words); };
        auto same = [&](const char * what, const std::vector<float> & is, const float * should, bool counts = true) {
            Far f;
            for (size_t i = 0; i < is.size(); i += words) compare(is.data() + i, should + i, words, f);
            printf("%s: bit-equal %d of %d, largest KL %.2e\n", what, f.equal, f.rows, f.kl);
            if (counts && f.kl > 1e-5) good = false;
        };
        const int32_t * next = text + chat->stored;
        const auto right = take(model->check({{chat.get(), next, 8, true}}), 8);
        chat->take_back(8);
        model->check({{chat.get(), next + 5, 8, true}});
        chat->take_back(8);
        same("8 rows after others that were taken back", take(model->check({{chat.get(), next, 8, true}}), 8), right.data());
        chat->take_back(8);
        model->repeat({{chat.get(), next + 3, 8, true}});
        same("8 rows after a check that did not count", take(model->check({{chat.get(), next, 8, true}}), 8), right.data());
        for (const int some : {1, 3, 5}) {       // as in a round: 8 rows are encoded, but fewer count
            chat->take_back(8);
            const auto alone = take(model->repeat({{chat.get(), next, some, true}}), some);
            model->only = some;
            const auto among = take(model->check({{chat.get(), next, 8, true}}), some);
            model->only = 0;
            same((std::to_string(some) + " rows that count of 8, and a check of " + std::to_string(some)).c_str(), among, alone.data());
        }
        chat->take_back(8);
        model->check({{chat.get(), next, 8, true}});
        chat->take_back(5);
        model->check({{chat.get(), next + 3, 2, true}});
        same("3 rows after 5 of 8 and then 2", take(model->check({{chat.get(), next + 5, 3, true}}), 3), right.data() + 5*words);
        chat->take_back(3);
        auto other = model->chat();
        model->read(*other, text, 48);
        const auto alone = take(model->check({{other.get(), text + 48, 5, true}}), 5);
        other->take_back(5);
        const auto both = take(model->check({{chat.get(), next + 5, 3, true}, {other.get(), text + 48, 5, true}}), 8);
        same("two chats in one check, first", {both.begin(), both.begin() + 3*ptrdiff_t(words)}, right.data() + 5*words);
        same("two chats in one check, second", {both.begin() + 3*ptrdiff_t(words), both.end()}, alone.data());
        // A tree of 12 rows against each of its paths as a chain. Then one path stays, and the next rows have to come out as behind that chain
        const int parents[12] = {0, 0, 1, 2, 0, 1, 5, 4, 7, 3, 8, 10};
        int32_t mixed[12];
        for (int i = 0; i < 12; ++i) mixed[i] = next[8 + (i*5)%12];
        for (int chats = 1; chats <= 2; ++chats) {
            std::vector<Part> parts;
            if (chats == 2) parts.push_back({other.get(), text + 53, 2, true});            // in front of it, so the tree's rows don't begin at 0
            parts.push_back({chat.get(), mixed, 12, true, parents});
            const auto all = take(model->repeat(parts), chats == 2 ? 14 : 12);
            const float * tree = all.data() + (chats == 2 ? 2*words : 0);
            std::vector<float> is, should;
            std::vector<int> path;
            for (int leaf : {9, 6, 11}) {
                path.clear();
                for (int r = leaf; ; r = parents[r]) { path.insert(path.begin(), r); if (!r) break; }
                std::vector<int32_t> chain;
                for (int r : path) { chain.push_back(mixed[r]); is.insert(is.end(), tree + size_t(r)*words, tree + size_t(r + 1)*words); }
                const auto one = take(model->repeat({{chat.get(), chain.data(), int(chain.size()), true}}), int(chain.size()));
                should.insert(should.end(), one.begin(), one.end());
            }
            same(chats == 2 ? "a tree behind another chat's rows, and its paths alone" : "a tree, and its paths alone", is, should.data(), model->trees());
            if (chats == 1) continue;
            // One path stays, but for its last row. Two chats that have read the same tokens: one with the tree, one with the chain
            std::vector<int32_t> chain;
            for (int r : path) chain.push_back(mixed[r]);
            path.pop_back();
            std::vector<float> right[2];
            for (int way = 0; way < 2; ++way) {
                auto one = model->chat();
                model->read(*one, text, 200);
                if (way) { model->check({{one.get(), chain.data(), int(chain.size()), true}}); one->take_back(1); }
                else { model->check({{one.get(), mixed, 12, true, parents}}); model->keep(*one, path); }
                right[way] = take(model->check({{one.get(), next + 20, 6, true}}), 6);
                one->take_back(2);
                const auto later = take(model->check({{one.get(), next + 26, 5, true}}), 5);
                right[way].insert(right[way].end(), later.begin(), later.end());
            }
            same("11 rows behind a path that stayed, and behind the same rows as a chain", right[0], right[1].data(), model->trees());
        }
    }

    printf("rows     ms a check    to send    on the chip    best   steps  waits      after %d stored tokens\n", chat->stored);
    const int repeats = getenv("CORE_REPEATS") ? atoi(getenv("CORE_REPEATS")) : 20;
    std::vector<int> sizes(tokens.begin() + 2, tokens.begin() + 2 + widths);
    for (int rows : {1, 2, 4, 8, 16}) if (std::find(sizes.begin(), sizes.end(), rows) == sizes.end()) sizes.push_back(rows);
    std::sort(sizes.begin(), sizes.end());
    const char * along = getenv("CORE_ALONG");
    if (const char * n = getenv("CORE_COUNT")) model->only = atoi(n);       // so many of a chat's rows count, the others are only encoded
    if (along) { sizes.clear(); for (const char * c = along; *c; c += *c == ',') sizes.push_back(int(strtol(c, (char **) &c, 10))); }
    FILE * losses = getenv("CORE_LOSSES") ? fopen(getenv("CORE_LOSSES"), "w") : nullptr, * routes = getenv("CORE_ROUTES") ? fopen(getenv("CORE_ROUTES"), "w") : nullptr;
    const int rest = getenv("CORE_REST") ? atoi(getenv("CORE_REST")) : 0;
    const size_t once = sizes.size();
    if (rest) for (size_t i = 0; i < once; ++i) sizes.push_back(sizes[i]);
    for (size_t at = 0; at < sizes.size(); ++at) {
        const int rows = sizes[at];
        if (at >= once) sleep(unsigned(rest));
        if (rest && at == once) printf("each after %d s of rest\n", rest);
        std::vector<double> total, sent, chip, fetched;
        double loss = 0;
        if (routes) model->watch = [&](const char * name, int, const float * v, int width) {
            if (strcmp(name, "experts")) return;
            fprintf(routes, "%d", rows);
            for (int k = 0; k < rows*width; ++k) fprintf(routes, " %d", ((const int32_t *) v)[k]);
            fprintf(routes, "\n");
        };
        for (int i = 0; i < repeats + 3; ++i) {
            if (i == 3) engine.times.clear();
            if (along) {        // as t_qwen4_check does it: the next tokens each time, and the loss of each row between two checks
                const int32_t * next = text + chat->stored;
                const float * s = model->check({{chat.get(), next, rows, true}});
                for (int r = 0; r < rows; ++r, s += words) {
                    const double top = *std::max_element(s, s + words);
                    double sum = 0;
                    for (size_t k = 0; k < words; ++k) sum += std::exp(double(s[k]) - top);
                    const double lost = top + std::log(sum) - double(s[next[r + 1]]);
                    loss += lost/rows/(repeats + 3);
                    if (losses) fprintf(losses, "%.9g\n", lost);
                }
            } else model->repeat({{chat.get(), text + chat->stored, rows, true}});
            if (i >= 3) { total.push_back(model->times.total); sent.push_back(model->times.sent); chip.push_back(model->times.chip); fetched.push_back(model->times.fetched); }
        }
        auto mid = [](std::vector<double> & v) { std::sort(v.begin(), v.end()); return v[v.size()/2]; };
        const double t = mid(total);
        printf("%4d %14.2f %10.2f %14.2f %7.2f %7d %6d\n", rows, t, mid(sent), mid(chip), total[0], model->times.steps, model->times.waits);
        if (const double f = mid(fetched); f > 0) printf("     of the time to send, %.2f ms were for values that the processor brings\n", f);
        if (along) printf("     loss %.4f over %d\n", loss, rows*(repeats + 3));
        if (engine.trace || engine.stamps) engine.report(repeats);
    }
    for (FILE * f : {losses, routes}) if (f) fclose(f);
    printf("footprint %.2f GB\n%s\n", footprint(), good ? "good" : "NOT GOOD");
    return good ? 0 : 1;
} }
