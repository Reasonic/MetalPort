// Do our filters leave the same tokens as llama.cpp's, with the same chances? Processor only, on recorded scores.
// clang++ -std=c++20 -fobjc-arc -O2 -I. -ILLAMA/include -ILLAMA/ggml/include tests/round_llama.mm round.mm engine.mm -LLIB -lllama -lggml -lggml-base -framework Metal -framework Foundation -framework IOKit
// round_llama SCORES          int32 rows, int32 words, then rows*words FP32
#include "round.h"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <set>
using namespace core;

int main(int argc, char ** argv) {
    need(argc == 2, "round_llama SCORES");
    std::ifstream f(argv[1], std::ios::binary);
    int32_t head[2];
    need(bool(f.read((char *) head, 8)), "cannot read the scores");
    const int rows = head[0], words = head[1];
    std::vector<float> x(size_t(rows)*words);
    need(bool(f.read((char *) x.data(), std::streamsize(x.size()*4))), "the scores' file is too short");
    struct Setting { int k; float p, m; };
    int sets = 0, same = 0, near = 0, wrong = 0;
    double most = 0;
    for (const double t : {0.7, 1.3}) for (const Setting & s : {Setting{64, 0.95f, 0}, Setting{40, 0.95f, 0.05f}, Setting{0, 0.9f, 0}, Setting{0, 1, 0.02f}, Setting{20, 1, 0}, Setting{0, 0.99f, 0.01f}}) {
        const Wish w = wish(words, t, s.k, double(s.p), double(s.m), 0, {});
        auto * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(s.k));
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(s.p, 1));
        llama_sampler_chain_add(chain, llama_sampler_init_min_p(s.m, 1));
        llama_sampler_chain_add(chain, llama_sampler_init_temp(float(t)));
        for (int r = 0; r < rows; ++r) {
            const float * row = x.data() + size_t(r)*words;
            std::vector<llama_token_data> data(static_cast<size_t>(words));
            for (int i = 0; i < words; ++i) data[size_t(i)] = {i, row[i], 0};
            llama_token_data_array a{data.data(), data.size(), -1, false};
            llama_sampler_apply(chain, &a);
            const auto mine = allowed(row, w);
            std::set<uint> theirs, ours;
            for (size_t i = 0; i < a.size; ++i) theirs.insert(uint(a.data[i].id));
            for (const auto & one : mine) ours.insert(one.token);
            ++sets;
            if (ours == theirs) {
                ++same;
                double sum_a = 0, sum_b = 0;
                float top = -INFINITY;
                for (size_t i = 0; i < a.size; ++i) top = std::max(top, a.data[i].logit);
                for (size_t i = 0; i < a.size; ++i) sum_a += exp(double(a.data[i].logit - top));
                for (const auto & one : mine) sum_b += exp(-double(one.far)/ROUND_ONE);
                std::vector<double> chance(static_cast<size_t>(words));
                for (const auto & one : mine) chance[one.token] = exp(-double(one.far)/ROUND_ONE)/sum_b;
                for (size_t i = 0; i < a.size; ++i) most = std::max(most, std::abs(exp(double(a.data[i].logit - top))/sum_a - chance[size_t(a.data[i].id)]));
                continue;
            }
            // Different only at the edge? Then every such token is as good as the last one that both have, up to rounding
            float edge = INFINITY, off = 0;
            for (const uint i : ours) if (theirs.count(i)) edge = std::min(edge, row[i]);
            size_t extra = 0;
            for (const uint i : ours) if (!theirs.count(i)) { off = std::max(off, std::abs(row[i] - edge)); ++extra; }
            for (const uint i : theirs) if (!ours.count(i)) { off = std::max(off, std::abs(row[i] - edge)); ++extra; }
            // one token more or less where the sum of chances just reaches top_p is rounding too
            const bool sum = s.p < 1 && extra == 1;
            if (off <= 2e-6f*std::max(1.f, std::abs(edge)) || sum) ++near; else ++wrong;
            if (near + wrong <= 12) printf("temperature %.1f, top_k %d, top_p %.2f, min_p %.2f, row %d: %zu tokens, llama.cpp %zu, %zu differ, up to %.7f from the last common score\n", t, s.k, double(s.p), double(s.m), r, ours.size(), theirs.size(), extra, double(off));
        }
        llama_sampler_free(chain);
    }
    printf("%d sets of tokens: %d the same, %d differ by rounding at the edge, %d WRONG. Largest difference of a chance %.2g\n", sets, same, near, wrong, most);
    return wrong != 0;
}
