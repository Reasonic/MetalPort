// t_piece_parts CORE_FOLDER MODEL.gguf LENGTH CHATS TEXT.ids ...: which part moves the scores when a prompt is read in long pieces? Each part alone stays within its limit, but 40 layers add up what is left.
// For stretches of each text: the prompt goes in sets of 16 rows through every part, which gives the bits of checks. That is the reference. Then again with every part in one piece, and with only one part
// in one piece and all others in sets. What counts is how far the scores of the prompt's last token and of the 63 behind it are from the reference: these are read in checks of 8 rows each time.
// KL is in thousandths of a nat, the mean over all tokens of all stretches with its standard error between stretches, which are independent. No verdict, it only points.
#include "../../../metalport/gguf/core/model.h"
#include <cmath>
#include <fstream>
#include <iterator>
using namespace core;
constexpr int BEHIND = 64, STEP = 8;

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    need(argc >= 6, "usage: t_piece_parts CORE_FOLDER MODEL.gguf LENGTH CHATS TEXT.ids ...");
    const int length = atoi(argv[3]), chats = atoi(argv[4]);
    Engine engine({argv[1]});
    auto model = open_model(engine, argv[2], length + BEHIND + ROWS, false);
    need(model->in_sets() && model->most > ROWS, "this model takes no long pieces");
    const size_t words = size_t(model->vocabulary());
    std::vector<float> ref(words*BEHIND), now(words*BEHIND);
    const auto go = [&](const int * ids, std::vector<float> & to) { @autoreleasepool {
        auto chat = model->chat();
        const float * s = model->read(*chat, ids, length);
        memcpy(to.data(), s, words*4);
        // The 63 tokens behind it. The last check is one row shorter
        for (int at = 1; at < BEHIND; at += STEP) { const int n = std::min(STEP, BEHIND - at); s = model->check({{chat.get(), ids + length + at - 1, n, true}}); memcpy(to.data() + size_t(at)*words, s, size_t(n)*words*4); }
    } };
    const std::vector<const char *> ways = {nullptr, "qwen4.mix", "qwen4.delta", "qwen4.attention", "qwen4.experts", "qwen4.ngram"};
    struct Sum { std::vector<double> mean; double last = 0, most = 0; int other = 0; };
    std::vector<Sum> sums(ways.size());
    int all = 0;
    for (int a = 5; a < argc; ++a) {
        std::ifstream f(argv[a]);
        const std::vector<int> ids((std::istream_iterator<int>(f)), {});
        const int step = length + BEHIND;
        need(int(ids.size()) >= step, "the text is too short");
        for (int i = 0; i < chats && (i + 1)*step <= int(ids.size()); ++i, ++all) {
            model->sets_only = true; model->but = nullptr;
            go(ids.data() + i*step, ref);
            for (size_t w = 0; w < ways.size(); ++w) {
                model->sets_only = ways[w]; model->but = ways[w];
                go(ids.data() + i*step, now);
                std::vector<double> kl(BEHIND);
                std::vector<int> other(BEHIND);
                double * to = kl.data(); int * turned = other.data();
                const float * x = ref.data(), * y = now.data();
                dispatch_apply(BEHIND, DISPATCH_APPLY_AUTO, ^(size_t r) {
                    const float * p = x + r*words, * q = y + r*words;
                    const size_t best = size_t(std::max_element(p, p + words) - p), mine = size_t(std::max_element(q, q + words) - q);
                    double P = 0, Q = 0, sum = 0;
                    for (size_t k = 0; k < words; ++k) { P += std::exp(double(p[k]) - p[best]); Q += std::exp(double(q[k]) - q[mine]); }
                    const double shift = std::log(Q) + q[mine] - std::log(P) - p[best];
                    for (size_t k = 0; k < words; ++k) sum += std::exp(double(p[k]) - p[best])/P*(double(p[k]) - double(q[k]) + shift);
                    to[r] = sum; turned[r] = best != mine;
                });
                auto & s = sums[w];
                double mean = 0;
                for (int r = 0; r < BEHIND; ++r) { mean += kl[size_t(r)]/BEHIND; s.most = std::max(s.most, kl[size_t(r)]); s.other += other[size_t(r)]; }
                s.mean.push_back(mean); s.last += kl[0];
            }
        }
    }
    printf("prompts of %d tokens, %d stretches. KL against the same prompt in sets of 16 rows, in thousandths\n", length, all);
    printf("%-26s %10s %8s %12s %10s %12s\n", "in one piece", "mean", "+-", "last token", "most", "other best");
    for (size_t w = 0; w < ways.size(); ++w) {
        const auto & s = sums[w];
        double m = 0, e = 0;
        for (double x : s.mean) m += x/all;
        for (double x : s.mean) e += (x - m)*(x - m);
        printf("%-26s %10.4f %8.4f %12.4f %10.2f %6d of %d\n", ways[w] ? ways[w] : "every part", m*1e3, all > 1 ? std::sqrt(e/(all - 1)/all)*1e3 : 0, s.last/all*1e3, s.most*1e3, s.other, all*BEHIND);
    }
    return 0;
} }
