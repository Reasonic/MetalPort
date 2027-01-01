// How many drafted tokens are worth checking. No model code, so it can be tested alone.
//
// A cycle that checks k drafted tokens takes draft + check[k+1] ms and keeps 1 + (accepted) tokens.
// The rule picks the k with the largest  expected tokens - time * rate, where rate is the tokens per ms
// of a cycle that drafts and then checks nothing: the price of the next token in a passage the draft
// cannot guess. The average speed of the request would be too high a price, because easy passages raise
// it and the hard tokens must be made anyway. It looks at every k, because a check can get cheaper per
// row at some widths. It drafts only while that beats plain generation.
//
// Times come from a table measured once at load. The rule never reads a clock during a request, so the
// same table and prompt give the same depths, also where a wider check rounds differently.
#pragma once
#include <algorithm>
#include <cmath>
#include <queue>
#include <vector>

struct DraftDepth {
    // Set once per worker.
    std::vector<double> check;      // check[r]: ms to check r rows, r >= 1. check[0] is unused.
    double draft = 0, feed = 0;     // ms for one draft pass, and to give the draft the kept rows
    int brief = 0;                  // tokens a shorter draft pass proposes, 0: there is only the full one
    double brief_draft = 0;         // ms for the shorter pass
    double sure = 0;                // optional: stop before the first token below this probability
    bool all = false;               // check every proposed token, for chips where a check of few rows costs
                                    // as much as one of many. Pausing stays: useless drafts still stop.

    // Tuning. Counts are cycles.
    static constexpr int BRANCHES = 4;      // most candidates to try after one guess
    static constexpr int BINS = 8, FIRST = 4, PROBE = 2, REST = 12, REST_MAX = 192;
    static constexpr double KEEP = .95, TRUST = 4, MARGIN = 1.02, HIT = .8;
    static constexpr double SOFT = 1.15, SLIP = .05;    // see grow()
    int soften = -1;                // 1: always, 0: never, -1: where every check costs about the same

    // Per request.
    double tried[BINS] = {}, right[BINS] = {};
    double tokens = 0, time = 0;    // recent drafting cycles, older ones fade
    int trial = FIRST, resting = 0, rest = REST;
    double hits = HIT*TRUST, seen = TRUST;  // of the tokens checked lately, for the size of the next pass
    bool shorter = false;           // size of the pass drafted last
    std::vector<int> bins;          // of the tokens proposed last
    bool drafted = false;
    // Totals for the report.
    int cycles = 0, rests = 0, briefs = 0;
    double planned = 0;             // ms by the table, drafting cycles only

    void reset() {
        std::fill(tried,tried+BINS,0.); std::fill(right,right+BINS,0.);
        tokens = time = planned = 0;
        trial = FIRST; resting = 0; rest = REST;
        hits = HIT*TRUST; seen = TRUST; shorter = false;
        bins.clear(); drafted = false;
        cycles = rests = briefs = 0;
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
    // The widest check costs about as much as one of two rows, as with the M5's matrix unit: the time goes into reading the
    // weights once. Then every check is full. All of them having one size also lets llama.cpp use its graph again.
    bool level() const { return check.size()>8 && check.back()<=1.35*check[2]; }

    // Could drafting pay if every token were right? With kernels that read all weights again for
    // every row the answer is no, and the draft never runs.
    bool possible() const {
        for (size_t r=2; r<check.size(); ++r)
            if (double(r)/((int(r)-1<=brief ? std::min(draft,brief_draft) : draft)+feed+check[r]) > plain()*MARGIN) return true;
        return false;
    }
    double cost() const { return shorter ? brief_draft : draft; }
    // Most tokens per ms with a pass that proposes up to n tokens, if each is right with chance q.
    double best(double q, int n, double pass) const {
        double top = 0, kept = 1, alive = 1;
        for (int k=1; k<=n && k+1<int(check.size()); ++k) {
            alive *= q; kept += alive;
            top = std::max(top,kept/(pass+feed+check[k+1]));
        }
        return top;
    }
    // Ask before the draft pass: how many tokens should it propose? limit is the full pass, and no more than
    // depth of them will be checked.
    int size(int limit, int depth) {
        const double q = hits/seen;
        shorter = brief>0 && brief<limit && !level() &&
                  (depth<=brief || best(q,brief,brief_draft) >= best(q,std::min(limit,depth),draft));
        briefs += shorter;
        return shorter ? brief : limit;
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
        const double r = all ? 0 : 1/(cost()+feed+check[1]);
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
    // A guess in a tree. parent: the guess before it, -1 after the last known token. pick: which candidate of its position.
    struct Guess { int parent, depth, pick; double p, alive; };
    double best_rate(int limit) const { return best(HIT,limit,cost()); }
    // The same choice for a tree, where one check may hold several candidates for a position. options(depth, pick) gives the
    // probabilities of the candidates at that depth after candidate pick of the depth before, or nothing where a branch ends.
    // Guesses are added in the order of their chance to be kept, so a sure passage gives a chain and an unsure one more branches.
    // Muse's draft is too sure of itself: guesses it gives 83% were right in 68%. So its probabilities are flattened a little, and
    // each guess loses 5% more for a right token that is not among the candidates. That puts some guesses less deep. On an M5 it kept
    // 2.0 to 4.1% more tokens for each step in four texts. Only for full checks: elsewhere the lower numbers also make checks shorter,
    // and an M4 Max wrote 24 texts 0.9% slower. Sorted by depth.
    template<class F> std::vector<Guess> grow(const F & options, int limit) {
        struct Wait { double alive; int order; Guess guess; bool operator<(const Wait & o) const { return alive!=o.alive ? alive<o.alive : order>o.order; } };
        std::priority_queue<Wait> open;
        int order = 0;
        const auto extend = [&](int parent, int depth, int pick, double alive) {
            std::vector<double> p = options(depth,pick);
            for (double & x : p) if (x<sure) x = 0;
            if (soften<0 ? level() : soften!=0) {
                double before = 0, sum = 0;
                for (double & x : p) { before += x; sum += x = std::pow(x,1/SOFT); }
                for (double & x : p) x *= sum>0 ? (1-SLIP)*before/sum : 0;
            }
            std::vector<int> by(p.size());
            for (size_t i=0; i<by.size(); ++i) by[i] = int(i);
            const size_t n = std::min(by.size(),size_t(BRANCHES));
            std::partial_sort(by.begin(),by.begin()+n,by.end(),[&](int a, int b) { return p[a]!=p[b] ? p[a]>p[b] : a<b; });
            for (size_t i=0; i<n; ++i) if (p[by[i]]>0) open.push({alive*p[by[i]],order++,{parent,depth,by[i],p[by[i]],alive*p[by[i]]}});
        };
        drafted = true;
        bins.clear();
        limit = std::min(limit,int(check.size())-2);
        // A row more is worth its time only at the speed this request reaches anyway. The lower price of choose() made trees
        // ask for a second pass over the weights too often: 58 tokens/s on the recorded drafts, 66 with this one.
        const double r = std::max(plain(),time>0 ? tokens/time : best_rate(limit));
        double gain = 0, best = -check[1]*r;
        size_t k = 0;
        std::vector<Guess> out;
        extend(-1,0,0,1);
        while (!open.empty() && int(out.size())<limit) {
            const Guess g = open.top().guess;
            open.pop();
            out.push_back(g);
            gain += g.alive;
            const double worth = gain-check[out.size()+1]*r;
            if (worth>best) { best = worth; k = out.size(); }
            extend(int(out.size())-1,g.depth+1,g.pick,g.alive);
        }
        if (level()) k = out.size();
        out.resize(k);
        // The cache wants rows in the order of their positions.
        std::vector<int> by(k), at(k);
        for (size_t i=0; i<k; ++i) by[i] = int(i);
        std::stable_sort(by.begin(),by.end(),[&](int a, int b) { return out[a].depth<out[b].depth; });
        for (size_t i=0; i<k; ++i) at[by[i]] = int(i);
        std::vector<Guess> sorted;
        for (int i : by) { sorted.push_back(out[i]); if (out[i].parent>=0) sorted.back().parent = at[out[i].parent]; }
        return sorted;
    }
    // After a tree of size guesses. Of the positions the target reached, tried had guesses, and at right of them the best one held.
    void learn(int kept, int size, int tried_first, int right_first) {
        if (!drafted) return;
        drafted = false;
        seen += tried_first;
        hits += right_first;
        account(kept,size);
    }
    // kept: tokens the target emitted in the last cycle, 1 + accepted ones.
    void learn(int kept) {
        if (!drafted) return;
        drafted = false;
        const int k = int(bins.size());
        for (int i=0; i<k && i<kept; ++i) {
            tried[bins[i]] += 1;
            right[bins[i]] += i+1<kept;
            seen += 1;
            hits += i+1<kept;
        }
        account(kept,k);
    }
    void account(int kept, int k) {
        hits *= KEEP; seen *= KEEP;
        const double spent = cost()+feed+check[k+1];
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
