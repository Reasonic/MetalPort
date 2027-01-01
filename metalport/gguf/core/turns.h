// Whose turn it is when several chats want an answer at once. Only one of them has the chip at a time, for a slice of half a second.
//
// - A short new question goes first, even in the middle of a slice, so that its first word comes soon.
// - Then those who write, and the shortest of the prompts that are still read, take turns. A longer prompt waits for a shorter one.
// - Nobody waits for more than EXTRA slices more than if all took plain turns, and who waited so long gets a whole slice.
// No model code, so it can be tested alone.
#pragma once
#include <cstdlib>
#include <vector>

struct Turn {
    int left = 0;               // tokens of the prompt that are not read yet, 0: it writes
    int waited = 0;             // slices of others since its last one
    bool begun = false;
    bool firm = false;          // it waited long, so nobody cuts this slice short
};

struct TurnRule {
    // ms. MP_TURN_MS is for tests.
    static double slice() { static const char * v = std::getenv("MP_TURN_MS"); static const double ms = v ? std::atof(v) : 500; return ms; }
    static constexpr int EXTRA = 2;
    static constexpr int SHORT = 512;       // tokens that can be read in about one slice

    // Who should go on. me: who has the chip, -1 if it has just finished. over: its slice has ended.
    static int next(const std::vector<Turn *> & all, int me, bool over) {
        const int n = int(all.size());
        int late = -1, quick = -1, other = -1, reader = -1;
        const auto longer = [&](int i, int than) { return than < 0 || all[i]->waited > all[than]->waited; };
        for (int i = 0; i < n; ++i) {
            const Turn & t = *all[i];
            if (i == me) continue;
            if (t.waited >= n-1+EXTRA && longer(i,late)) late = i;
            if (!t.left && longer(i,other)) other = i;
            if (t.left && (reader < 0 || t.left < all[reader]->left)) reader = i;
        }
        if (reader >= 0 && all[reader]->left <= SHORT) quick = reader;
        const int mine = me < 0 ? 0 : all[me]->left;
        if (me >= 0 && !over) return quick >= 0 && !all[quick]->begun && !all[me]->firm && (!mine || mine > all[quick]->left) ? quick : me;
        if (late >= 0) { all[late]->firm = true; return late; }
        if (mine && mine <= SHORT && (quick < 0 || mine <= all[quick]->left)) return me;
        if (quick >= 0) return quick;
        if (reader >= 0 && (!mine || other >= 0) && longer(reader,other)) return reader;
        if (other >= 0) return other;
        return reader >= 0 && (me < 0 || all[reader]->left < mine) ? reader : me;
    }

    // The chip goes from one to another, or a slice ends and the same one goes on.
    static void pass(const std::vector<Turn *> & all, int me) {
        for (int i = 0; i < int(all.size()); ++i) if (i != me) ++all[i]->waited;
        if (me >= 0) { all[me]->waited = 0; all[me]->firm = false; }
    }
};

// How many tokens of a prompt fit in one slice here. Learned from the pieces that were read while somebody waited.
struct PieceSize {
    static constexpr int SIZES[] = {128,256,512,1024,2048,4096}, N = 6, FIRST = 1;
    double ms[N] = {};
    void took(int tokens, double time) {
        for (int i = 0; i < N; ++i) if (tokens == SIZES[i]) ms[i] = ms[i] ? (ms[i]+time)/2 : time;
    }
    int most(double slice) const {
        int i = FIRST;
        while (i && ms[i] > slice) --i;
        while (i+1 < N && ms[i] && (ms[i+1] ? ms[i+1] : 2*ms[i]) <= slice) ++i;
        return SIZES[i];
    }
};
