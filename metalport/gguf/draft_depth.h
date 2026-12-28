// How many drafted tokens are worth checking. No model code, so it can be tested alone.
//
// A cycle that checks k drafted tokens takes draft + check[k+1] ms and keeps 1 + (accepted) tokens.
// The rule picks the k with the largest  expected tokens - time * rate, where rate is the tokens per ms
// this request reaches anyway. It looks at every k, because a check can get cheaper per row at some
// widths. It drafts only while that beats plain generation.
//
// Times come from a table measured once at load. The rule never reads a clock during a request, so the
// same table and prompt give the same depths, also where a wider check rounds differently.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

struct DraftDepth {
    // Set once per worker.
    std::vector<double> check;      // check[r]: ms to check r rows, r >= 1. check[0] is unused.
    double draft = 0, feed = 0;     // ms for one draft pass, and to give the draft the kept rows
    double sure = 0;                // optional: stop before the first token below this probability

    // Tuning. Counts are cycles.
    static constexpr int BINS = 8, FIRST = 4, PROBE = 2, REST = 12, REST_MAX = 192;
    static constexpr double KEEP = .95, TRUST = 4, MARGIN = 1.02;

    // Per request.
    double tried[BINS] = {}, right[BINS] = {};
    double tokens = 0, time = 0;    // recent drafting cycles, older ones fade
    int trial = FIRST, resting = 0, rest = REST;
    std::vector<int> bins;          // of the tokens proposed last
    bool drafted = false;
    // Totals for the report.
    int cycles = 0, rests = 0;
    double planned = 0;             // ms by the table, drafting cycles only

    void reset() {
        std::fill(tried,tried+BINS,0.); std::fill(right,right+BINS,0.);
        tokens = time = planned = 0;
        trial = FIRST; resting = 0; rest = REST;
        bins.clear(); drafted = false;
        cycles = rests = 0;
    }
    static int bin(double p) {
        static const double edge[BINS-1] = {.2,.4,.6,.75,.86,.94,.985};
        return int(std::upper_bound(edge,edge+BINS-1,p)-edge);
    }
    // The draft's own probability, corrected by how often tokens this sure were right in this request.
    double chance(double p) const {
        const int b = bin(p);
        return (right[b]+TRUST*p)/(tried[b]+TRUST);
    }
    double plain() const { return 1/check[1]; }
    double rate() const { return time>0 ? std::max(plain(),tokens/time) : plain(); }

    // Could drafting pay if every token were right? With kernels that read all weights again for
    // every row the answer is no, and the draft never runs.
    bool possible() const {
        for (size_t r=2; r<check.size(); ++r)
            if (double(r)/(draft+feed+check[r]) > plain()*MARGIN) return true;
        return false;
    }
    // Ask before drafting. False: generate this token without a draft.
    bool wanted() {
        drafted = false;
        if (!possible()) return false;
        if (resting>0) { --resting; return false; }
        return true;
    }
    // Probability of each drafted token given the ones before it. Returns how many to check.
    int choose(const std::vector<double> & p, int limit) {
        drafted = true;
        bins.clear();
        limit = std::min({limit,int(p.size()),int(check.size())-2});
        const double r = rate();
        double alive = 1, gain = 0, best = -check[1]*r;
        int k = 0;
        for (int i=0; i<limit && p[i]>=sure; ++i) {
            alive *= chance(p[i]);
            gain += alive;
            const double worth = gain-check[i+2]*r;
            if (worth>best) { best = worth; k = i+1; }
        }
        for (int i=0; i<k; ++i) bins.push_back(bin(p[i]));
        return k;
    }
    // kept: tokens the target emitted in the last cycle, 1 + accepted ones.
    void learn(int kept) {
        if (!drafted) return;
        drafted = false;
        const int k = int(bins.size());
        for (int i=0; i<k && i<kept; ++i) {
            tried[bins[i]] += 1;
            right[bins[i]] += i+1<kept;
        }
        const double spent = draft+feed+check[k+1];
        tokens = tokens*KEEP+kept;
        time = time*KEEP+spent;
        planned += spent;
        ++cycles;
        if (trial>0) --trial;
        if (trial>0) return;
        if (tokens/time > plain()*MARGIN) { rest = REST; return; }
        // Drafting costs more than it saves here. Pause, then look again with a short trial.
        ++rests;
        resting = rest;
        rest = std::min(rest*2,REST_MAX);
        trial = PROBE;
        tokens = time = 0;
    }
};
