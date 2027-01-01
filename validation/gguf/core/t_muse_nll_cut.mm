// Muse's prompts in pieces of up to 256 rows on texts, against stock's log probabilities from muse_nll.cpp: the change of perplexity and its error. t_muse_nll.mm does the same for long pieces.
// t_muse_nll_cut MODEL KERNELS SEED FILE ...     Each prompt is cut into pieces of LEAST=33 to MOST=256 rows, all sizes equally likely, from SEED alone. What is left at the end is shorter.
// A piece gives the scores of its last 16 rows. Counted are stock's places among those. CHECKS=1 reads everything in checks of 16 rows instead and counts the same places, to see what the pieces add.
// The error is the standard error over the means of the prompts. SUMS=FILE gets a line "text prompt mean places same" for each prompt, for several runs together.
#include "model.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
using namespace core;

struct Sum { std::vector<double> means; int same = 0, places = 0; };
static void say(const char * name, const Sum & s) {
    double mean = 0, off = 0; const double n = double(s.means.size());
    for (const double x : s.means) mean += x/n;
    for (const double x : s.means) off += (x - mean)*(x - mean);
    const double change = (std::exp(-mean) - 1)*100, error = n > 1 ? std::sqrt(off/(n - 1)/n)*std::exp(-mean)*100 : 1e9;
    printf("%-28s perplexity %+.3f%% +- %.3f, with 2 errors %+.3f%%: %s. Best token the same at %d of %d places (%.2f%%), %zu prompts\n", name, change, error, change + 2*error,
        change + 2*error < 1 ? "below 1%" : "NOT below 1%", s.same, s.places, 100.0*s.same/s.places, s.means.size());
}
int main(int argc, char ** argv) { @autoreleasepool {
    need(argc > 4, "t_muse_nll_cut MODEL KERNELS SEED FILE ...");
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const auto number = [](const char * name, int other) { const char * v = getenv(name); return v ? atoi(v) : other; };
    const int least = number("LEAST", 33), most = number("MOST", 256); const bool checks = number("CHECKS", 0);
    Engine engine({argv[2]});
    const auto model = open_model(engine, argv[1], 4096, false);
    const int whole = model->most; const size_t size = size_t(model->vocabulary());
    need(whole >= most && least > 0 && most >= least, "sizes of the pieces");
    printf("%d rows:%s\n%d rows:%s\nseed %s, pieces of %d to %d rows%s\n", least, model->used(least).c_str(), most, model->used(most).c_str(), argv[3], least, most, checks ? ", read in checks of 16" : "");
    std::mt19937 chance{unsigned(atoi(argv[3]))};
    FILE * sums = getenv("SUMS") ? fopen(getenv("SUMS"), "a") : nullptr;
    const auto chat = model->chat(); Sum all; std::map<int, int> sizes; double chip = 0; long rows = 0;
    for (int a = 4; a < argc; ++a) {
        FILE * f = fopen(argv[a], "rb"); int head[3];
        const auto want = [&](void * v, size_t n) { need(f && fread(v, 4, n, f) == n, "a file is too short"); };
        want(head, 3);
        const int n = head[0], prompts = head[1], places = head[2], first = n/4; Sum text;
        need((n - 1 - first + 1)/2 == places, "places of the file");
        for (int p = 0; p < prompts; ++p) @autoreleasepool {
            struct Place { float value; int best; };
            std::vector<int32_t> ids(static_cast<size_t>(n)); std::vector<Place> stock(static_cast<size_t>(places));
            want(ids.data(), ids.size()); want(stock.data(), stock.size()*2);
            chat->forget(); double sum = 0; int count = 0; const int before = text.same;
            for (int at = 0, k; at < n; at += k) {
                k = std::min(n - at, least + int(chance()%unsigned(most - least + 1))); const int seen = std::min(k, ROWS); ++sizes[(k + 31)/32*32]; rows += k;
                const float * scores = nullptr;
                if (checks) { model->most = ROWS; for (int i = 0, m; i < k - seen; i += m) { m = std::min(ROWS, k - seen - i); model->start(*chat, ids.data() + at + i, m); need(model->finish(), "scores"); chip += model->times.chip; } model->start(*chat, ids.data() + at + k - seen, seen, {}, seen - 1); }
                else model->start(*chat, ids.data() + at, k, {}, seen - 1);
                need(scores = model->finish(), "scores"); chip += model->times.chip;
                const int from = at + k - seen; double mine[ROWS] = {}; int best[ROWS] = {}; double * to = mine; int * to_best = best; const int32_t * words = ids.data();
                const auto asked = [=](int i) { return i >= first && i < n - 1 && (i - first)%2 == 0; };
                dispatch_apply(size_t(seen), DISPATCH_APPLY_AUTO, ^(size_t r) {
                    const int i = from + int(r); if (!asked(i)) return;
                    const float * l = scores + r*size; const auto top = int(std::max_element(l, l + size) - l); double z = 0;
                    for (size_t j = 0; j < size; ++j) z += std::exp(double(l[j]) - l[top]);
                    to[r] = double(l[words[i + 1]]) - l[top] - std::log(z); to_best[r] = top;
                });
                for (int r = 0; r < seen; ++r) { const int i = from + r; if (!asked(i)) continue; const auto & s = stock[size_t(i - first)/2]; sum += mine[r] - double(s.value); text.same += best[r] == s.best; ++count; }
            }
            need(count && std::isfinite(sum), "a prompt without a number");
            text.means.push_back(sum/count); text.places += count;
            if (sums) { fprintf(sums, "%s %d %.9f %d %d\n", argv[a], p, sum/count, count, text.same - before); fflush(sums); }
        }
        fclose(f);
        const std::string name = argv[a]; say(name.substr(name.rfind('/') + 1).c_str(), text);
        all.means.insert(all.means.end(), text.means.begin(), text.means.end()); all.same += text.same; all.places += text.places;
    }
    say("ALL", all);
    printf("pieces by size:"); for (const auto & [s, k] : sizes) printf(" up to %d: %d", s, k); printf("\n%ld tokens, %.2f ms each on the chip\n", rows, chip/double(rows));
    if (sums) fclose(sums);
    return 0;
} }
