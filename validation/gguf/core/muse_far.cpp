// How far one reading of a prompt is from another: muse_far IS SHOULD [S,c], two files of muse_dump or t_muse_long (LONG_OUT). Processor only.
// S,c: IS was read as S tokens and then pieces of c behind them. Then the places in the first S and those behind them count on their own, and a bad place comes with its piece and where the
// window of 2,048 fills up. SHOW="2119 2999": these places in any case
// Per layer the mean and the largest error of the stream, relative to the length of a row, and whose the largest is. Per token the mean over the layers,
// the scores' KL and whether the best token is the same. A file without the stream (all 0) gives only the scores.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

struct Dump {
    int head[3];
    std::vector<int> ids, at;
    std::vector<float> stream, scores;
    size_t words = 202048, width = 6656;
    explicit Dump(const char * path) {
        FILE * f = fopen(path, "rb");
        const auto get = [&](auto & v, size_t n) { v.resize(n); if (fread(v.data(), 4, n, f) != n) { printf("%s is too short\n", path); exit(1); } };
        if (!f || fread(head, 4, 3, f) != 3) { printf("no %s\n", path); exit(1); }
        get(ids, size_t(head[0])); get(at, size_t(head[2])); get(stream, size_t(head[1])*at.size()*width); get(scores, at.size()*words);
        fclose(f);
    }
};

int main(int c, char ** v) {
    if (c != 3 && c != 4) return 2;
    int first = 0, each_piece = 0;
    if (c == 4 && (sscanf(v[3], "%d,%d", &first, &each_piece) != 2 || first < 0 || each_piece < 1)) return 2;
    const Dump is(v[1]), should(v[2]);
    if (is.ids != should.ids || is.at != should.at || is.head[1] != should.head[1]) { printf("the files are not of the same text and rows\n"); return 1; }
    const size_t rows = is.at.size(), layers = size_t(is.head[1]), K = is.width, W = is.words;
    std::vector<double> each(rows, 0), most(rows, 0);
    if (std::any_of(is.stream.begin(), is.stream.end(), [](float x) { return x != 0; })) for (size_t l = 0; l < layers; ++l) {
        double sum = 0, top = 0, rest = 0; size_t who = 0;
        for (size_t r = 0; r < rows; ++r) {
            double off = 0, all = 0;
            for (size_t d = 0; d < K; ++d) { const double a = is.stream[(l*rows + r)*K + d], b = should.stream[(l*rows + r)*K + d]; off += (a - b)*(a - b); all += b*b; }
            const double e = std::sqrt(off/all);
            sum += e; each[r] += e/double(layers); most[r] = std::max(most[r], e);
            if (e > top) { rest = std::max(rest, top); top = e; who = r; } else rest = std::max(rest, e);
        }
        if (l%5 == 0 || l + 1 == layers || sum/double(rows) > 0.1) printf("layer %2zu: mean error %.4f, largest %.4f at token %d, the next %.4f\n", l, sum/double(rows), top, is.at[who], rest);
    }
    std::vector<int> shown;
    if (const char * list = getenv("SHOW")) { std::istringstream s(list); for (int t; s >> t;) shown.push_back(t); }
    for (const bool later : {false, true}) {
        if (!later && !first) continue;
        int same = 0, close = 0, counted = 0; double all = 0, high = 0; std::vector<double> kls, gaps;
        for (size_t r = 0; r < rows; ++r) {
            if ((is.at[r] >= first) != later) continue;
            ++counted;
            const float * a = is.scores.data() + r*W, * b = should.scores.data() + r*W;
            double za = 0, zb = 0, kl = 0;
            const size_t ia = size_t(std::max_element(a, a + W) - a), ib = size_t(std::max_element(b, b + W) - b);
            for (size_t i = 0; i < W; ++i) { za += std::exp(double(a[i]) - a[ia]); zb += std::exp(double(b[i]) - b[ib]); }
            for (size_t i = 0; i < W; ++i) { const double p = std::exp(double(b[i]) - b[ib])/zb; if (p > 0) kl += p*((double(b[i]) - b[ib] - std::log(zb)) - (double(a[i]) - a[ia] - std::log(za))); }
            const double gap = b[ib] - b[ia];       // how much better stock's best is than ours, in stock's own scores
            same += ia == ib; close += ia == ib || gap < 0.5; all += kl; high = std::max(high, kl); kls.push_back(kl);
            if (ia != ib) gaps.push_back(gap);
            std::string piece;
            if (each_piece && later) { const int from = first + (is.at[r] - first)/each_piece*each_piece, to = std::min(from + each_piece, is.head[0]); piece = ", piece " + std::to_string(from) + " to " + std::to_string(to) + (to <= 2048 ? ", window not full" : from >= 2048 ? ", window full before it" : ", window full from its token " + std::to_string(2048 - from)); }
            if (std::find(shown.begin(), shown.end(), is.at[r]) != shown.end() || ia != ib || each[r] > 0.05 || most[r] > 0.3 || kl > 0.02)
                printf("token %4d (id %6d): mean error %.4f, largest %.4f, KL %.2e, %s best token (stock's is %.2f higher)%s\n", is.at[r], is.ids[size_t(is.at[r])], each[r], most[r], kl, ia == ib ? "same" : "OTHER", gap, piece.c_str());
        }
        if (!counted && !later) continue;
        if (!counted) { printf("no place behind %d\n", first); return 1; }
        std::sort(kls.begin(), kls.end()); std::sort(gaps.begin(), gaps.end());
        printf("%s%d tokens: same best token at %d, or less than 0.5 apart at %d, at most %.2f apart. KL mean %.2e, middle %.2e, largest %.2e, over 0.02 at %td\n", !first ? "" : later ? "behind the stored ones, " : "in the first piece, ", counted, same, close, gaps.empty() ? 0 : gaps.back(),
            all/counted, kls[kls.size()/2], high, kls.end() - std::upper_bound(kls.begin(), kls.end(), 0.02));
    }
}
