// Whose turn it is when several chats want an answer at once. Only one of them has the chip at a time, for a slice of half a second.
//
// - A short new question goes first, even in the middle of a slice, so that its first word comes soon.
// - Then those who write, and the shortest of the prompts that are still read, take turns. A longer prompt waits for a shorter one.
// - While somebody writes, what is read without a round in between takes no longer than pause(): one small piece, or several short questions. So no
//   answer pauses for longer than that and a round.
// - Nobody waits for more than EXTRA slices more than if all took plain turns, and who waited so long gets a whole slice.
// No model code, so it can be tested alone.
#pragma once
#include <cmath>
#include <cstdlib>
#include <vector>

struct Turn {
    int left = 0;               // tokens of the prompt that are not read yet, 0: it writes
    int waited = 0;             // slices of others since its last one
    bool firm = false;          // it waited long, so nobody cuts this slice short
};

struct TurnRule {
    // ms. MP_TURN_MS is for tests.
    static double slice() { static const char * v = std::getenv("MP_TURN_MS"); static const double ms = v ? std::atof(v) : 500; return ms; }
    static double pause() { return 0.7*slice(); }       // so long a piece may take while somebody writes
    static constexpr int EXTRA = 2;
    static constexpr int SHORT = 512;       // tokens that can be read in about one slice

    // Who should go on. me: who has the chip, -1 if it has just finished. over: its slice has ended. read: a piece was the last thing that
    // happened, maybe of somebody who writes now, and nothing else fits in pause().
    static int next(const std::vector<Turn *> & all, int me, bool over, bool read) {
        const int n = int(all.size());
        int late = -1, quick = -1, other = -1, reader = -1, writer = -1;
        const auto longer = [&](int i, int than) { return than < 0 || all[i]->waited > all[than]->waited; };
        for (int i = 0; i < n; ++i) {
            const Turn & t = *all[i];
            if (i == me) continue;
            if (read && !t.left && longer(i,writer)) writer = i;
            if (t.waited >= n-1+EXTRA && longer(i,late)) late = i;
            if (!t.left && longer(i,other)) other = i;
            if (t.left && (reader < 0 || t.left < all[reader]->left)) reader = i;
        }
        if (read && writer < 0 && me >= 0 && !all[me]->left) writer = me;
        if (writer >= 0) return writer;
        if (reader >= 0 && all[reader]->left <= SHORT) quick = reader;
        const int mine = me < 0 ? 0 : all[me]->left;
        if (me >= 0 && !over) return quick >= 0 && !all[me]->firm && (!mine || mine > all[quick]->left) ? quick : me;
        if (late >= 0) { all[late]->firm = true; return late; }
        if (mine && mine <= SHORT && (quick < 0 || mine <= all[quick]->left)) return me;
        if (quick >= 0) return quick;
        if (reader >= 0 && (!mine || other >= 0) && longer(reader,other)) return reader;
        if (other >= 0) return other;
        return reader >= 0 && (me < 0 || all[reader]->left < mine) ? reader : me;
    }

    // The chip goes from one to another, or a slice ends and the same one goes on.
    static void pass(const std::vector<Turn *> & all, int me) {
        for (int i = 0; i < int(all.size()); ++i) if (i != me) { ++all[i]->waited; all[i]->firm = false; }
        if (me >= 0) all[me]->waited = 0;
    }
};

// How many tokens of a prompt fit in so much time here. Learned from the pieces that were read.
struct PieceSize {
    static constexpr int SIZES[] = {64,128,192,256,384,512,1024,2048,4096}, N = 9, FIRST = 3;
    double ms[N] = {};
    void took(int tokens, double time) {
        for (int i = 0; i < N; ++i) if (tokens <= SIZES[i]) { if (4*tokens > 3*SIZES[i]) ms[i] = ms[i] ? (ms[i]+time)/2 : time; return; }
    }
    // A size that was never read: a larger one takes its share of the nearest one that was, a smaller one more than its share, because short pieces use
    // the chip less well. M4 Max, 64 to 1,024 tokens: 298, 575, 765, 1,253, 1,830 ms, so half the tokens take about 0.6 of the time. An M5 is nearer to one half.
    double guess(int i) const {
        for (int d = 0; d < N; ++d) for (int k : {i-d,i+d}) if (k >= 0 && k < N && ms[k]) return ms[k]*std::pow(double(SIZES[i])/SIZES[k],i < k ? 0.7 : 1);
        return 0;
    }
    double cost(int tokens) const {
        for (int i = 0; i < N; ++i) if (tokens <= SIZES[i]) return guess(i);
        return guess(N-1)*tokens/SIZES[N-1];
    }
    int most(double time) const {
        int i = N-1;
        while (i && guess(i) > time) --i;
        return guess(i) ? SIZES[i] : SIZES[FIRST];
    }
};
