// Whose turn it is when several chats want an answer at once. Only one of them has the chip at a time, for a slice of half a second.
//
// - A short new question goes first, even in the middle of a slice, so that its first word comes soon.
// - Then those who write, and the shortest of the prompts that are still read, take turns. A longer prompt waits for a shorter one.
// - Small pieces cost far more time for each token than large ones. So those who write get some rounds ahead before a large piece of somebody else, and
//   their text is handed out evenly while that is read. Nobody sees a pause, and no text waits for longer than held().
// - With MP_HAND_OUT=0 no text waits. Then a piece takes no longer than pause() while somebody writes.
// - Who is alone reads in pieces as large as the engine likes them. A short new question breaks such a piece off, until much time was lost that way.
// - Behind a large piece short questions get as much time as it took, if there are so many.
// - A long prompt ends within 1.5 times its fair share: its time alone, times those who are there at each moment. If it gets late, those who write only
//   get one round between its pieces.
// - Nobody waits for more than EXTRA slices more than if all took plain turns, and who waited so long gets a whole slice.
// No model code, so it can be tested alone.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

struct Turn {
    int left = 0;               // tokens of the prompt that are not read yet, 0: it writes
    int waited = 0;             // slices of others since its last one
    bool firm = false;          // it waited long, so nobody cuts this slice short
    double lost = 0;            // ms of its pieces that were broken off
    bool hurry = false;         // it reads and is late
    double behind = 0;          // then: when it would end if only it were read from now on, in times of its time alone. Whoever has the most goes first
    double share = 0;           // ms of the chip that were its fair part until now, as long as it reads
};

struct TurnRule {
    // ms. MP_TURN_MS is for tests.
    static double slice() { static const char * v = std::getenv("MP_TURN_MS"); static const double ms = v ? std::atof(v) : 500; return ms; }
    static double pause() { return 0.7*slice(); }       // so long a piece may take while somebody writes
    static double show() { return pause(); }            // so often an answer shows something while another prompt is read
    static double large() { return 3.9*slice(); }       // so long a piece may take if there is text for that time
    static double held() { return 3.9*slice(); }        // so long a text may wait
    static constexpr int EXTRA = 2;
    static constexpr int LARGE = 1024;      // tokens of a piece while others wait and nobody writes
    static constexpr int SHORT = 512;       // tokens that can be read in about one slice

    // After something was read: how long those who write have the chip before the next piece. Their part of all who are there, but not more than what was read.
    // hurry: somebody who reads is late. Small pieces are slow, so that begins long before all of its fair part has passed.
    static constexpr double HURRY = 0.2;
    static double rest(double read_ms, int writing, int reading, bool hurry, bool large = false) {
        const double part = read_ms*std::min(1.0,double(writing)/std::max(1,reading));
        return hurry ? 0 : large ? part : std::min(part,slice());
    }

    // Who should go on. me: who has the chip, -1 if it has just finished. over: its slice has ended. read: a piece was the last thing that
    // happened, maybe of somebody who writes now, and nothing else fits in pause(). shorts: it is the turn of the short questions.
    static int next(const std::vector<Turn *> & all, int me, bool over, bool read, bool shorts = false) {
        const int n = int(all.size());
        const int writes = std::any_of(all.begin(),all.end(),[](const Turn * t) { return !t->left; });
        shorts = shorts && std::any_of(all.begin(),all.end(),[](const Turn * t) { return t->left && t->left <= SHORT && !t->hurry; });
        int late = -1, quick = -1, other = -1, reader = -1, writer = -1;
        const auto longer = [&](int i, int than) { return than < 0 || all[i]->waited > all[than]->waited; };
        for (int i = 0; i < n; ++i) {
            const Turn & t = *all[i];
            if (i == me) continue;
            if (read && !t.left && longer(i,writer)) writer = i;
            if ((t.waited >= n-1+EXTRA || (t.hurry && t.waited >= 1+2*writes)) && !(shorts && t.left > SHORT) && (late >= 0 && t.hurry && all[late]->hurry ? t.behind > all[late]->behind : longer(i,late))) late = i;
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
    static constexpr int SIZES[] = {64,128,192,256,384,512,768,1024,2048,4096}, N = 10, FIRST = 3;
    double ms[N] = {};
    void took(int tokens, double time) {
        for (int i = 0; i < N; ++i) if (tokens <= SIZES[i]) { if (4*tokens > 3*SIZES[i]) ms[i] = ms[i] ? (ms[i]+time)/2 : time; return; }
    }
    // A size that was never read: a larger one takes its share of the nearest one that was, a smaller one more than its share, because short pieces use
    // the chip less well. M4 Max, 64 to 1,024 tokens: 298, 575, 765, 1,253, 1,830 ms, so half the tokens take about 0.6 of the time. An M5 is nearer to one half.
    double guess(int i) const {
        int low = i, high = i;
        while (low >= 0 && !ms[low]) --low;
        while (high < N && !ms[high]) ++high;
        if (low >= 0 && high < N && low < high) return ms[low]*std::pow(double(SIZES[i])/SIZES[low],std::log(ms[high]/ms[low])/std::log(double(SIZES[high])/SIZES[low]));
        for (int d = 0; d < N; ++d) for (int k : {i-d,i+d}) if (k >= 0 && k < N && ms[k]) return ms[k]*std::pow(double(SIZES[i])/SIZES[k],i < k ? 0.7 : 1);
        return 0;
    }
    double cost(int tokens) const {
        for (int i = 0; i < N; ++i) if (tokens <= SIZES[i]) return guess(i);
        return guess(N-1)*tokens/SIZES[N-1];
    }
    // The same in pieces as large as possible, with nobody else there.
    double alone(int tokens) const {
        double best = 0;
        for (int i = 0; i < N; ++i) if (ms[i] && (!best || ms[i]/SIZES[i] < best)) best = ms[i]/SIZES[i];
        return best*tokens;
    }
    int most(double time) const {
        int i = N-1;
        while (i && guess(i) > time) --i;
        return guess(i) ? SIZES[i] : SIZES[FIRST];
    }
};
