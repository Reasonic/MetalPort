// t_apart CORE_FOLDER MODEL.gguf SCORES_FOLDER LENGTH CHATS TEXT.ids ...: is reading a prompt in long pieces worse than reading it in checks of 16 rows, or only rounded differently?
// Both against stock llama.cpp (t_apart_stock.cpp, the same arguments), on the prompt's last token and the 63 behind it. And stock against itself, with the prompt in ubatches of 512 and of 16: the distance that
// another grouping alone makes in this model. KL in thousandths of a nat, mean over all tokens with the standard error between stretches, which are independent. Loss: the change against stock in percent of perplexity.
#include "../../../metalport/gguf/core/model.h"
#include <array>
#include <cmath>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
using namespace core;
constexpr int BEHIND = 64, STEP = 8;

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    need(argc >= 7, "usage: t_apart CORE_FOLDER MODEL.gguf SCORES_FOLDER LENGTH CHATS TEXT.ids ...");
    const int length = atoi(argv[4]), chats = atoi(argv[5]), step = length + BEHIND;
    Engine engine({argv[1]});
    auto model = open_model(engine, argv[2], step + ROWS, false);
    need(model->in_sets() && model->most > ROWS, "this model takes no long pieces");
    const size_t words = size_t(model->vocabulary()), block = words*BEHIND;
    struct Stretch { std::vector<int> ids; };
    std::vector<Stretch> all;
    for (int a = 6; a < argc; ++a) {
        std::ifstream f(argv[a]);
        const std::vector<int> ids((std::istream_iterator<int>(f)), {});
        need(int(ids.size()) >= step, "the text is too short");
        for (int i = 0; i < chats && (i + 1)*step <= int(ids.size()); ++i) all.push_back({{ids.begin() + i*step, ids.begin() + (i + 1)*step}});
    }
    const auto open_scores = [&](const char * name) {
        const std::string path = std::string(argv[3]) + "/" + name + ".scores";
        const int f = ::open(path.c_str(), O_RDONLY);
        struct stat s;
        need(f >= 0 && !fstat(f, &s) && size_t(s.st_size) == all.size()*block*4, "stock's scores are missing or belong to other stretches");
        void * m = mmap(nullptr, size_t(s.st_size), PROT_READ, MAP_PRIVATE, f, 0);
        need(m != MAP_FAILED, "can't read stock's scores");
        close(f);
        return (const float *) m;
    };
    const float * stock512 = open_scores("512"), * stock16 = open_scores("16");
    std::vector<float> pieces(block), sets(block);
    const auto go = [&](const int * ids, std::vector<float> & to, bool in_sets) { @autoreleasepool {
        auto chat = model->chat();
        model->sets_only = in_sets;
        const float * s = model->read(*chat, ids, length);
        memcpy(to.data(), s, words*4);
        for (int at = 1; at < BEHIND; at += STEP) { const int n = std::min(STEP, BEHIND - at); s = model->check({{chat.get(), ids + length + at - 1, n, true}}); memcpy(to.data() + size_t(at)*words, s, size_t(n)*words*4); }
    } };
    // What is compared: [0] is the one whose probabilities count
    enum { STOCK, STOCK_16, PIECES, SETS };
    const char * names[] = {"stock", "stock, ubatches of 16", "our pieces", "our checks of 16"};
    const std::array<int, 2> pairs[] = {{STOCK, STOCK_16}, {STOCK, PIECES}, {STOCK, SETS}, {STOCK_16, PIECES}, {STOCK_16, SETS}, {SETS, PIECES}};
    constexpr size_t PAIRS = std::size(pairs);
    std::vector<double> kl[PAIRS], loss[4];             // by stretch
    int other[PAIRS] = {};
    double most[PAIRS] = {};
    for (size_t i = 0; i < all.size(); ++i) {
        const int * ids = all[i].ids.data();
        go(ids, pieces, false); go(ids, sets, true);
        const float * from[] = {stock512 + i*block, stock16 + i*block, pieces.data(), sets.data()};
        const float * const * scores = from;
        struct Row { double kl[PAIRS], loss[4]; bool other[PAIRS]; };
        std::vector<Row> rows(BEHIND);
        Row * to = rows.data();
        const auto * list = pairs;
        dispatch_apply(BEHIND, DISPATCH_APPLY_AUTO, ^(size_t r) {
            size_t best[4]; double shift[4];            // log of the sum of all
            for (int w = 0; w < 4; ++w) {
                const float * s = scores[w] + r*words;
                best[w] = size_t(std::max_element(s, s + words) - s);
                double sum = 0;
                for (size_t k = 0; k < words; ++k) sum += std::exp(double(s[k]) - s[best[w]]);
                shift[w] = std::log(sum) + s[best[w]];
                to[r].loss[w] = shift[w] - s[ids[size_t(length) + r]];           // row r knows all tokens before this one
            }
            for (size_t p = 0; p < PAIRS; ++p) {
                const float * x = scores[list[p][0]] + r*words, * y = scores[list[p][1]] + r*words;
                const double a = shift[list[p][0]], b = shift[list[p][1]];
                double sum = 0;
                for (size_t k = 0; k < words; ++k) { const double l = double(x[k]) - a; if (l > -40) sum += std::exp(l)*(l - (double(y[k]) - b)); }
                to[r].kl[p] = sum; to[r].other[p] = best[list[p][0]] != best[list[p][1]];
            }
        });
        for (size_t p = 0; p < PAIRS; ++p) {
            double mean = 0;
            for (const auto & r : rows) { mean += r.kl[p]/BEHIND; other[p] += r.other[p]; most[p] = std::max(most[p], r.kl[p]); }
            kl[p].push_back(mean);
        }
        for (int w = 0; w < 4; ++w) { double mean = 0; for (const auto & r : rows) mean += r.loss[w]/BEHIND; loss[w].push_back(mean); }
    }
    const auto with_error = [](const std::vector<double> & v) {
        double m = 0, e = 0;
        for (double x : v) m += x/double(v.size());
        for (double x : v) e += (x - m)*(x - m);
        return std::pair(m, std::sqrt(e/double(v.size() - 1)/double(v.size())));
    };
    const auto less = [](const std::vector<double> & a, const std::vector<double> & b) { std::vector<double> d(a.size()); for (size_t i = 0; i < a.size(); ++i) d[i] = a[i] - b[i]; return d; };
    printf("prompts of %d tokens, %zu stretches. KL in thousandths\n%-22s %-22s %10s %8s %10s %16s\n", length, all.size(), "from", "to", "mean", "+-", "most", "other best");
    for (size_t p = 0; p < PAIRS; ++p) { const auto [m, e] = with_error(kl[p]); printf("%-22s %-22s %10.4f %8.4f %10.2f %6d of %zu\n", names[pairs[p][0]], names[pairs[p][1]], m*1e3, e*1e3, most[p]*1e3, other[p], all.size()*BEHIND); }
    // the same stretches, so what they have in common falls out
    { const auto [m, e] = with_error(less(kl[1], kl[2])); printf("our pieces are further from stock than our checks by %.4f +- %.4f\n", m*1e3, e*1e3); }
    { const auto [m, e] = with_error(less(kl[1], kl[0])); printf("our pieces are further from stock than stock in ubatches of 16 by %.4f +- %.4f\n", m*1e3, e*1e3); }
    for (int w = 1; w < 4; ++w) { const auto [m, e] = with_error(less(loss[w], loss[0])); printf("perplexity against stock, %s: %+.3f%% +- %.3f\n", names[w], (std::exp(m) - 1)*100, e*100); }
    return 0;
} }
