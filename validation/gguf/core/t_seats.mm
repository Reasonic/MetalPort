// t_seats KERNELS TARGET.gguf DRAFT.gguf TOKENS: is memory that the caller gives back (mp_give) really free for macOS, or does something in the engine still hold it? What counts is the memory that Metal says it has
// allocated, less all that was taken and not given back. That is the engine's own, and giving something back must not let it grow.
//   together   eight chats write together, and then all of them go
//   one stays  seven of eight go while a round of the last one is under way, and it goes on writing
//   stop       eight go in the middle of their answers, behind two rounds that nobody wanted. And a chat goes whose prompt was given up
//   window     a block that no row sees any more goes while a round of its own chat is under way. It may stay until that round is over
//   copies     a chat begins with copies of another one's blocks and state, which goes then
//   asked      two chats and a copy of a state go after all that a caller can ask about them (mp_back, mp_cut and the others), as the worker does for each answer
// Control: CORE_FAULT=seats, where the engine's seats go on naming the blocks of their last chats. Has to be seen.
// CORE_MODELS=FOLDER: with the Neural Engine, after its models have loaded. Ends with 1 if anything is held.
#include "../../../metalport/gguf/core/engine_c.h"
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <unistd.h>
#include <vector>

constexpr int ROOM = 4096;
constexpr double MOST = 5e5;            // bytes that may come or go beside the blocks, which are larger
using Ids = std::vector<int32_t>;
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static bool bad = false;
static void check(bool good, const char * what) { if (!good) bad = true; printf("  %-96s %s\n", what, good ? "yes" : "NO"); }
[[noreturn]] static void quit(const char * what, const char * why = "") { printf("NOT GOOD: %s %s\n", what, why); exit(1); }

static mp_engine * e;
static mp_info info;
static id<MTLDevice> device;
static double lent = 0;                 // bytes taken and not given back
static double pages(uint64_t bytes) { return double((bytes + 16383)/16384*16384); }
static double own() { @autoreleasepool { return double(device.currentAllocatedSize) - lent; } }
static void must(int result, const char * what) { if (result != MP_OK) quit(what, mp_error(e)); }
struct Block { mp_piece p{}; uint64_t bytes = 0; };
static Block take(uint64_t bytes) { Block b; b.bytes = bytes; must(mp_take(e, bytes, &b.p), "memory"); memset(b.p.at, 0, bytes); lent += pages(bytes); return b; }
static void give(Block & b) { if (!b.bytes) return; must(mp_give(e, &b.p), "giving back"); lent -= pages(b.bytes); b.bytes = 0; }
static int32_t give_up(void *) { return 1; }

struct Chat {
    uint64_t number; int stored = 0; bool over = false;
    Ids text = Ids(ROOM + 1); int prompt;
    std::vector<uint64_t> table[MP_KINDS]; std::vector<Block> blocks[MP_KINDS]; Block state;
    explicit Chat(const Ids & p) : prompt(int(p.size())) { static uint64_t last; number = ++last; std::copy(p.begin(), p.end(), text.begin()); if (info.state) state = take(info.state); }
    Chat(const Chat &) = delete;
    ~Chat() { for (auto & kind : blocks) for (auto & b : kind) give(b); give(state); }
    void room(int upto) { for (int k = 0; k < info.kinds; ++k) while (int(blocks[k].size())*info.block < upto) { blocks[k].push_back(take(info.bytes[k]*uint64_t(info.block))); table[k].push_back(blocks[k].back().p.place); } }
    mp_part part() const {
        mp_part p{};
        p.chat = number; p.stored = stored; p.entries = int32_t(table[0].size()); p.text = text.data(); p.token = text[size_t(stored)]; p.left = 500; p.state = state.p.place; p.choice.top_p = 1;
        for (int k = 0; k < info.kinds; ++k) p.table[k] = table[k].data();
        return p;
    }
    bool read(int32_t (*stop)(void *) = nullptr, const std::vector<mp_copy> & copies = {}) {     // the whole prompt. False: it was given up
        for (bool first = true; stored < prompt; first = false) {
            const int n = mp_cut(e, stored, prompt - stored, 0);
            room(stored + n);
            const mp_part p = part();
            mp_result r;
            must(mp_read(e, &p, text.data() + stored, n, prompt - stored - n, n == prompt - stored, 0, copies.data(), first ? int32_t(copies.size()) : 0), "a piece");
            must(mp_wait(e, stop, nullptr, &r), "waiting for a piece");
            if (r.stopped) return false;
            stored += n;
            if (stored == prompt) text[size_t(stored)] = r.part[0].tokens[0];
        }
        return true;
    }
};
using Chats = std::vector<std::unique_ptr<Chat>>;
static int under_way = 0;
static void send(const Chats & chats, size_t count, const std::vector<mp_copy> & copies = {}) {
    std::vector<mp_part> parts;
    for (size_t i = 0; i < count; ++i) { chats[i]->room(chats[i]->stored + info.rows*(under_way + 1)); parts.push_back(chats[i]->part()); }
    must(mp_round(e, parts.data(), int32_t(count), copies.data(), int32_t(copies.size())), "a round");
    ++under_way;
}
static void wait(const Chats & chats, size_t count) {
    mp_result r;
    must(mp_wait(e, nullptr, nullptr, &r), "waiting for a round");
    --under_way;
    for (size_t i = 0; i < count; ++i) { auto & c = *chats[i]; const auto & g = r.part[i]; std::copy(g.tokens, g.tokens + g.count, c.text.begin() + c.stored + 1); c.stored += g.count; c.over = c.over || g.over; }
}
static void rounds(const Chats & chats, size_t count, int n) { for (int i = 0; i < n; ++i) { send(chats, count); wait(chats, count); } }
// The engine's own memory fell back to this, at most half a second later: the system may free it a little after we let go
static double grown(double before) { double g = own() - before; for (const double from = now(); g > MOST && now() - from < 500; g = own() - before) usleep(5000); return g; }
static void free_again(double before, double gave, const char * what) { const double g = grown(before); printf("  gave %.1f MB back, and the engine still holds %.1f MB of it\n", gave/1e6, std::max(0., g)/1e6); check(gave > 1.5*MOST && g <= MOST, what); }

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc != 5) quit("usage: t_seats KERNELS TARGET DRAFT TOKENS");
    std::ifstream f(argv[4]);
    const Ids tokens((std::istream_iterator<int32_t>(f)), std::istream_iterator<int32_t>());
    size_t at = 0;
    const auto stretch = [&](int n) { if (at + size_t(n) > tokens.size()) at = 0; if (size_t(n) > tokens.size()) quit("the text is too short"); at += size_t(n); return Ids(tokens.begin() + long(at) - n, tokens.begin() + long(at)); };
    device = MTLCreateSystemDefaultDevice();
    char why[512];
    if (!(e = mp_open(argv[1], argv[2], argv[3], getenv("CORE_MODELS"), ROOM, why, sizeof why))) quit(why);
    mp_about(e, &info);
    if (getenv("CORE_MODELS")) for (const double from = now(); info.piece <= 1024 && now() - from < 60e3; mp_about(e, &info)) usleep(50000);
    uint64_t least = UINT64_MAX;
    for (int k = 0; k < info.kinds; ++k) least = std::min(least, info.bytes[k]*uint64_t(info.block));
    printf("%s: %d kinds of blocks, the smallest has %.1f MB, a state %.1f MB, pieces of at most %d\n", info.architecture, info.kinds, double(least)/1e6, double(info.state)/1e6, info.piece);
    if (double(least) < 1.5*MOST) quit("a block is too small to be seen");

    const auto some = [&](int count, int n) { Chats all; for (int i = 0; i < count; ++i) { all.push_back(std::make_unique<Chat>(stretch(n))); all.back()->read(); } return all; };
    const auto go = [&](Chats & chats, size_t keep) { const double before = lent; chats.resize(keep); return before - lent; };
    const auto together = [&](int n, const char * what, bool held) {
        auto chats = some(MP_CHATS, n);
        rounds(chats, MP_CHATS, 3);
        const double before = own(), gave = go(chats, 0);
        if (!held) return free_again(before, gave, what);
        const double g = grown(before);
        printf("  gave %.1f MB back, and the engine still holds %.1f MB of it\n", gave/1e6, g/1e6);
        check(g > (gave - double(MP_CHATS)*pages(info.state))/2, what);
    };
    printf("together\n"); together(300, "eight chats that wrote together are free", false);
    printf("one stays\n");
    {
        auto chats = some(MP_CHATS, 60);
        rounds(chats, MP_CHATS, 2);
        rounds(chats, 1, 1);
        send(chats, 1);
        const double before = own(), gave = go(chats, 1);
        free_again(before, gave, "the seven that went are free while the other one's round is under way");
        wait(chats, 1);
        rounds(chats, 1, 3);
        const double then = own(), last = go(chats, 0);
        free_again(then, last, "then the last one, too");
    }
    printf("stop\n");
    {
        auto chats = some(MP_CHATS, 60);
        rounds(chats, MP_CHATS, 1);
        while (under_way < info.ahead) send(chats, MP_CHATS);
        while (under_way) wait(chats, MP_CHATS);
        double before = own(), gave = go(chats, 0);
        free_again(before, gave, "eight that stopped in the middle are free");
        chats.push_back(std::make_unique<Chat>(stretch(300)));
        if (chats[0]->read(give_up)) printf("  the prompt was read before anybody could give it up\n");
        before = own(); gave = go(chats, 0);
        free_again(before, gave, "the one whose prompt was given up is free");
    }
    printf("window\n");
    int kind = -1;
    for (int k = 0; k < info.kinds; ++k) if (info.window[k] && (kind < 0 || info.window[k] < info.window[kind])) kind = k;
    if (kind < 0 || info.window[kind] + 2*info.block > ROOM) printf("  no kind of blocks with a window: nothing to test\n");
    else {
        auto chats = some(1, info.window[kind] + info.block + 20);
        rounds(chats, 1, 1);
        send(chats, 1);
        auto & c = *chats[0];
        const double before = own(), had = lent;
        give(c.blocks[kind][0]); c.table[kind][0] = 0;
        const double gave = had - lent;
        printf("  while the round is under way the engine holds %.1f MB of it\n", std::max(0., own() - before)/1e6);
        wait(chats, 1);
        free_again(before, gave, "a block that went during a round is free behind it");
        rounds(chats, 1, 2);
        const double then = own(), last = go(chats, 0);
        free_again(then, last, "then the rest, too");
    }
    printf("copies\n");
    {
        auto chats = some(1, 300);
        const auto & a = *chats[0];
        Ids longer(a.text.begin(), a.text.begin() + a.stored + 1);
        const Ids more = stretch(40);
        longer.insert(longer.end(), more.begin(), more.end());
        chats.push_back(std::make_unique<Chat>(longer));
        auto & b = *chats[1];
        b.stored = a.stored;
        b.room(b.prompt);
        std::vector<mp_copy> copies;
        for (int k = 0; k < info.kinds; ++k) for (size_t i = 0; int(i)*info.block < a.stored; ++i) copies.push_back({a.table[k][i], b.table[k][i]});
        if (info.state) copies.push_back({a.state.p.place, b.state.p.place});
        b.read(nullptr, copies);
        std::swap(chats[0], chats[1]);
        double before = own(), gave = go(chats, 1);
        free_again(before, gave, "the chat that was copied is free");
        rounds(chats, 1, 2);
        before = own(); gave = go(chats, 0);
        free_again(before, gave, "then the copy, too");
    }
    // What a call leaves in the thread's pool stays, as the worker's thread has none. This thread's one is only emptied at the end, which is the same
    printf("asked\n");
    {
        auto chats = some(2, 300);
        rounds(chats, 2, 2);
        const int then = chats[0]->stored;
        Block copy;
        if (info.state) copy = take(info.saved);
        send(chats, 2, info.state ? std::vector<mp_copy>{{chats[0]->state.p.place, copy.p.place}} : std::vector<mp_copy>{});
        wait(chats, 2);
        if (info.state) check(mp_back(e, copy.p.place, then) && !mp_back(e, copy.p.place, then + 1), "the copy is where the chat was");
        for (const auto & c : chats) check(mp_back(e, c->state.p.place, c->stored) && (!info.state || !mp_back(e, c->state.p.place, 1)), "a chat can go on from where it is");
        for (int i = 0; i < 100; ++i) for (const auto & c : chats) {        // everything else that can be asked, while the memory is there
            mp_info about; mp_about(e, &about);
            if (about.block != info.block || mp_cut(e, c->stored, 100, 0) <= 0 || !mp_error(e) || !mp_notes(e)) quit("another question has no answer");
            must(mp_soon(e, c->text.data(), c->stored, c->stored + 1), "what comes soon");
        }
        double before = own(); const double had = lent;
        give(copy);
        if (info.state) free_again(before, had - lent, "a copy that was asked about is free");
        before = own(); const double gave = go(chats, 0);
        free_again(before, gave, "two chats that were asked about are free");
    }
    printf("control: seats that go on naming the blocks of their last chats\n");
    setenv("CORE_FAULT", "seats", 1);
    together(60, "is seen", true);
    unsetenv("CORE_FAULT");
    printf("and as at first\n"); together(60, "eight chats that wrote together are free", false);
    if (lent > 0) quit("the test itself forgot something");
    mp_close(e);
    printf("%s\n", bad ? "NOT GOOD" : "good");
    return bad;
} }
