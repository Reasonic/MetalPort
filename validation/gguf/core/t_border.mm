// t_border KERNELS TARGET.gguf DRAFT.gguf TOKENS [LENGTH ...]: does a prompt through engine_c.h leave the same values behind as the model when it is called directly? Lengths 300, 1100 and 3900 without a list.
// A test that compares the border only with itself can't see a fault that hits both sides, like a state that goes on from the wrong place. So first the model and its writer read each prompt in a chat with memory of its own
// and write 16 tokens behind the first one. Then the program closes them, opens the border and compares bit for bit: all that the chat keeps behind the prompt (its state, and every block of the target and of the
// draft; of a block that only some rows still see, nothing), the tokens, and the number of rounds. Both divide the prompt as the engine likes it best, with new memory, so every bit has to be the same.
// Then through the border alone, with the longest prompt:
//   beside   another chat writes two rounds between the pieces, and a third one reads the second length in turns with the first. Every one as alone
//   stop     somebody gives up in the middle of the second piece, or of the first one if there is no other. How long that takes, and the chat goes on rightly: with the rest, or with other tokens if the piece didn't count.
//            Then a new chat on its memory
//   wait     the longest call, as nobody else gets the chip before it ends
//   fault    with two pieces in turns: one of them fails (CORE_FAULT=turn). An error within LIMIT_MS, and every later call fails
//   product  with the Neural Engine: it fails twice at the first product of a prompt (CORE_FAULT=product), in an engine opened anew. The GPU reads alone from then on, also the rest of this prompt. The values as from the model
//            directly with the same fault. Qwen4: the longest prompt, and the processor calculates that product. Muse: the second one, whose piece is given up, so all of it is as read by the GPU alone.
//            After its rest the Neural Engine works again
// Controls: a prompt with one other token has to have other values. CONTROL=place: the engine notes the wrong place of the state on purpose, which has to be seen.
// CORE_TWO=N: two pieces in turns on the GPU from N tokens on. CORE_LONG=N with CORE_MODELS=FOLDER: with the Neural Engine, both sides. WAIT=SECONDS: most time for its models to load, 60. SHORT=1: only the values behind the prompts, and the faults. Ends with 1 if anything differs.
#include "../../../metalport/gguf/core/engine_c.h"
#include "../../../metalport/gguf/core/muse_draft/writer.h"
#include "../../../metalport/gguf/core/qwen4_draft/writer.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <unistd.h>

using namespace core;
constexpr int ROOM = 4096, WANT = 17;                   // tokens of an answer: the prompt's first one and 16 behind it
constexpr double LIMIT_MS = 5000, MIDDLE = 100;
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static bool bad = false;
static void check(bool good, const char * what) { if (!good) bad = true; printf("  %-88s %s\n", what, good ? "yes" : "NO"); }
using Bytes = std::vector<char>;
using Ids = std::vector<int32_t>;
// What a prompt leaves, and the answer behind it. blocks: [kind][block], empty: no row sees all of it any more
struct Left { Bytes state; std::vector<std::vector<Bytes>> blocks; Ids tokens; int rounds = 0; double ms = 0; };
// The first block of a kind that the next row sees as a whole
static int seen_from(int window, int stored) { return window ? (std::max(0, stored - window + 1) + BLOCK - 1)/BLOCK : 0; }
static size_t apart(const Bytes & a, const Bytes & b) { size_t n = a.size() > b.size() ? a.size() - b.size() : b.size() - a.size(); for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) n += a[i] != b[i]; return n; }
static bool same(const Left & is, const Left & should, bool say = true) {
    bool good = true;
    size_t all = should.state.size();
    if (const size_t n = apart(is.state, should.state)) { good = false; if (say) printf("    state: %zu of %zu bytes differ\n", n, should.state.size()); }
    need(is.blocks.size() == should.blocks.size(), "kinds of blocks");
    for (size_t k = 0; k < should.blocks.size(); ++k) {
        need(is.blocks[k].size() == should.blocks[k].size(), "number of blocks");
        for (size_t i = 0; i < should.blocks[k].size(); ++i) {
            all += should.blocks[k][i].size();
            if (const size_t n = apart(is.blocks[k][i], should.blocks[k][i])) { good = false; if (say) printf("    kind %zu, block %zu: %zu of %zu bytes differ\n", k, i, n, should.blocks[k][i].size()); }
        }
    }
    need(all > 1000000, "there was hardly anything to compare");
    return good;
}
static bool same_words(const Left & is, const Left & should) { return is.tokens.size() == size_t(WANT) && is.tokens == should.tokens && is.rounds == should.rounds; }

// ---- the model directly
// failing: three more readings behind all others, the prompt `hurt` with a product that fails twice, and then `next` and `hurt` again, which the GPU reads alone
static void directly(char ** argv, const std::vector<Ids> & prompts, std::vector<Left> & all, bool failing, size_t hurt, size_t next) { @autoreleasepool {
    Engine engine({argv[1]});
    if (getenv("CORE_MODELS")) engine.models = getenv("CORE_MODELS");
    auto model = open_model(engine, argv[2], ROOM, false);
    std::unique_ptr<Writer> writer;
    if (model->file.texts["general.architecture"] == "qwen4exp") writer = std::make_unique<qwen4_draft::Writer>(engine, *model, argv[3]); else writer = std::make_unique<muse_draft::Writer>(engine, *model, argv[3]);
    writer->walk();
    if (getenv("CORE_MODELS")) for (const double from = now(); model->largest(ROOM, 0) == model->most && now() - from < 1e3*(getenv("WAIT") ? atof(getenv("WAIT")) : 60);) usleep(50000);
    printf("directly: pieces of at most %d tokens\n", model->largest(ROOM, 0));
    const auto shelves = writer->shelves();
    const Wish best = wish(model->vocabulary(), 0, 0, 1, 0, 0, {});
    const auto one = [&](const Ids & p) { @autoreleasepool {
        Left left;
        auto chat = writer->chat();
        const double from = now();
        const int first = choose(writer->read(*chat, p.data(), int(p.size())), best, 0);
        left.ms = now() - from;
        need(first >= 0 && chat->stored == int(p.size()), "the prompt's scores are no numbers");
        if (model->states()) { const char * s = chat->memory().at(0).first + size_t(chat->turn)*model->place(); left.state.assign(s, s + model->place()); }        // memory() begins with the states, place 0 and 1 of all layers
        const auto & draft = model->file.texts["general.architecture"] == "qwen4exp" ? static_cast<qwen4_draft::Memory &>(*chat->extra).held : static_cast<muse_draft::Memory &>(*chat->extra).held;
        for (size_t k = 0; k < shelves.size(); ++k) {
            id<MTLBuffer> b = (id<MTLBuffer>) (k < chat->held.size() ? chat->held[k] : draft.at(k - chat->held.size()));
            const size_t bytes = shelves[k].bytes*BLOCK;
            left.blocks.emplace_back();
            for (int i = 0; i*BLOCK < chat->stored; ++i) { const char * at = (const char *) b.contents + size_t(i)*bytes; left.blocks[k].push_back(i < seen_from(shelves[k].window, chat->stored) ? Bytes() : Bytes(at, at + bytes)); }
        }
        left.tokens = {first};
        writer->begin({{chat.get(), best, WANT - 1, uint32_t(first)}}, writer->rows());
        while (writer->send()) {}
        while (const Record * r = writer->next()) { while (writer->send()) {} left.tokens.insert(left.tokens.end(), r->tokens, r->tokens + r->kept); left.rounds += r->kept > 0; }
        printf("directly: %4zu tokens in %7.1f ms, then %zu tokens, %d rounds\n", p.size(), left.ms, left.tokens.size(), left.rounds);
        all.push_back(std::move(left));
    } };
    for (const auto & p : prompts) one(p);
    if (!failing) return;
    setenv("CORE_FAULT", "product", 1);
    one(prompts[hurt]);
    unsetenv("CORE_FAULT");
    one(prompts[next]);
    one(prompts[hurt]);
} }

// ---- through the border
static mp_engine * e;
static mp_info info;
static void must(int result, const char * what) { if (result != MP_OK) { printf("%s: %s\n", what, mp_error(e)); exit(1); } }
static mp_piece take(uint64_t bytes) { mp_piece p; must(mp_take(e, bytes, &p), "memory"); memset(p.at, 0, bytes); return p; }
struct Talker {
    uint64_t number; int stored = 0, count = 0, rounds = 0, calls = 0, stopped = 0; double longest = 0;
    Ids text = Ids(ROOM + 1), prompt;
    std::vector<uint64_t> table[MP_KINDS]; std::vector<mp_piece> blocks[MP_KINDS];
    mp_piece state{}, copy{};
    explicit Talker(const Ids & p) : prompt(p) { static uint64_t last; number = ++last; if (info.state) { state = take(info.state); copy = take(info.saved); } }
    ~Talker() {
        for (auto & kind : blocks) for (auto & b : kind) must(mp_give(e, &b), "giving a block back");
        if (info.state) { must(mp_give(e, &state), "giving a state back"); must(mp_give(e, &copy), "giving a copy back"); }
    }
    void room(int upto) { for (int k = 0; k < info.kinds; ++k) while (int(blocks[k].size())*info.block < upto) { blocks[k].push_back(take(info.bytes[k]*uint64_t(info.block))); table[k].push_back(blocks[k].back().place); } }
    mp_part part(int left) const {
        mp_part p{};
        p.chat = number; p.stored = stored; p.entries = int32_t(table[0].size()); p.text = text.data(); p.token = text[size_t(stored)]; p.left = left; p.state = state.place; p.choice.top_p = 1;
        for (int k = 0; k < info.kinds; ++k) p.table[k] = table[k].data();
        return p;
    }
    // The next piece of its prompt, as large as the engine likes it. False: all of it is read
    bool piece(int32_t (*stop)(void *) = nullptr) {
        const int rest = int(prompt.size()) - stored;
        if (rest <= 0) return false;
        const int n = mp_cut(e, stored, rest, 0);
        memcpy(text.data() + stored, prompt.data() + stored, size_t(n)*4);
        room(stored + n);
        const mp_part p = part(1);
        mp_result r;
        const double from = now();
        must(mp_read(e, &p, text.data() + stored, n, rest - n, n == rest, 0, nullptr, 0), "a piece");
        must(mp_wait(e, stop, nullptr, &r), "waiting for a piece");
        longest = std::max(longest, now() - from); ++calls;
        if ((stopped = r.stopped)) return true;
        stored += n;
        if (stored == int(prompt.size())) { need(r.part[0].count == 1, "a prompt got no first token"); text[size_t(stored)] = r.part[0].tokens[0]; count = 1; }
        return true;
    }
    void look(Left & left) const {           // all of its blocks
        left.blocks.clear();
        for (int k = 0; k < info.kinds; ++k) { left.blocks.emplace_back(); for (int i = 0; i*info.block < stored; ++i) { const char * at = (const char *) blocks[k][size_t(i)].at; left.blocks.back().push_back(i < seen_from(info.window[k], stored) ? Bytes() : Bytes(at, at + info.bytes[k]*uint64_t(info.block))); } }
    }
    void write(int want, int most) {        // rounds until it has so many tokens, or `most` rounds. The first one behind a prompt copies the state, as the engine finds it
        int sent = 0, got = 0;
        bool over = count >= want;
        while (true) {
            for (; !over && sent - got < info.ahead && sent < most; ++sent) {
                const bool first = info.state && !rounds && !sent;
                room(stored + info.rows*(sent - got + 1));
                const mp_part p = part(want - count);
                const mp_copy keep = {state.place, copy.place};
                must(mp_round(e, &p, 1, &keep, first), "a round");
            }
            if (sent == got) return;
            mp_result r;
            must(mp_wait(e, nullptr, nullptr, &r), "waiting for a round");
            ++got; over = r.part[0].over;
            std::copy(r.part[0].tokens, r.part[0].tokens + r.part[0].count, text.begin() + stored + 1);
            stored += r.part[0].count; count += r.part[0].count; rounds += r.part[0].count > 0;
        }
    }
    void finish(Left & left) {              // the answer behind the prompt. The state as the first round's copy brought it
        write(WANT, 1 << 30);
        left.tokens.assign(text.begin() + long(prompt.size()), text.begin() + stored + 1);
        left.rounds = rounds;
        const uint64_t notes = info.saved - (info.state - info.saved);
        if (info.state) left.state.assign((const char *) copy.at + notes, (const char *) copy.at + info.saved);
    }
};
static Left whole(Talker & t) { Left l; const double from = now(); while (t.piece()) {} l.ms = now() - from; t.look(l); t.finish(l); return l; }

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 5) fail("usage: t_border KERNELS TARGET DRAFT TOKENS [LENGTH ...]");
    std::vector<int> lengths;
    for (int a = 5; a < argc; ++a) lengths.push_back(atoi(argv[a]));
    if (lengths.empty()) lengths = {300, 1100, 3900};
    std::ifstream f(argv[4]);
    const Ids text((std::istream_iterator<int32_t>(f)), std::istream_iterator<int32_t>());
    constexpr int SHORT = 60, OTHER = 300;
    size_t at = 0;
    std::vector<Ids> prompts;
    const auto stretch = [&](int n) { need(n > ROWS && n + WANT + 2*ROWS <= ROOM && at + size_t(n) <= text.size(), "a length, or the text is too short"); at += size_t(n); return Ids(text.begin() + long(at) - n, text.begin() + long(at)); };
    for (const int n : lengths) prompts.push_back(stretch(n));
    const Ids small = stretch(SHORT), other = stretch(OTHER + BLOCK);
    const bool two = getenv("CORE_TWO") || (getenv("CORE_LONG") && getenv("CORE_MODELS"));
    const size_t last = size_t(std::max_element(lengths.begin(), lengths.end()) - lengths.begin()), second = prompts.size() > 1 ? (last ? last - 1 : 1) : 0;
    const bool moe = strstr(argv[2], "wen4"), failing = getenv("CORE_MODELS") && !getenv("CORE_TWO") && (!moe || getenv("CORE_LONG"));       // Muse takes the Neural Engine without CORE_LONG
    const size_t hurt = moe ? last : second, next = moe ? second : 0;       // the GPU alone needs 18 s for Muse's longest prompt
    std::vector<Left> right;
    directly(argv, prompts, right, failing, hurt, next);

    const auto open = [&] {
        char why[512];
        if (!(e = mp_open(argv[1], argv[2], argv[3], getenv("CORE_MODELS"), ROOM, why, sizeof why))) fail("%s", why);
        mp_about(e, &info);
        if (!getenv("CORE_MODELS")) return;
        for (const double from = now(); info.piece <= WIDEST && now() - from < 1e3*(getenv("WAIT") ? atof(getenv("WAIT")) : 60); mp_about(e, &info)) usleep(50000);
        check(info.piece > WIDEST, "the Neural Engine is ready");       // also if the system had its models and they were there at once
    };
    open();
    printf("through the border: %s, pieces of at most %d, a state of %.1f MB, %d kinds of blocks with %.3f MB for a token\n", info.architecture, info.piece, double(info.state)/1e6, info.kinds, double(std::accumulate(info.bytes, info.bytes + info.kinds, uint64_t(0)))/1e6);
    double longest = 0;
    std::vector<int> calls;
    for (size_t i = 0; i < prompts.size(); ++i) {
        Talker t(prompts[i]);
        const Left is = whole(t);
        printf("%4zu tokens in %7.1f ms (%+.1f), %d calls, the longest %.1f ms, %zu tokens in %d rounds\n", prompts[i].size(), is.ms, is.ms - right[i].ms, t.calls, t.longest, is.tokens.size(), is.rounds);
        check(same(is, right[i]), "behind the prompt: every value as from the model directly");
        check(same_words(is, right[i]), "the answer and its rounds, too");
        longest = std::max(longest, t.longest);
        calls.push_back(t.calls);
    }
    if (!getenv("SHORT")) {
    printf("controls\n");
    {
        Ids changed = prompts[0];
        changed[changed.size()/2] = changed[changed.size()/2 + 1] == changed[changed.size()/2] ? changed[0] : changed[changed.size()/2 + 1];
        Talker t(changed);
        check(!same(whole(t), right[0], false), "one other token in the prompt is seen");
    }
    if (const char * v = getenv("CONTROL"); v && info.state) {
        setenv("CORE_FAULT", v, 1);
        Talker t(prompts[last]);
        check(!same(whole(t), right[last], false), "a wrong note about the state's place is seen");
        unsetenv("CORE_FAULT");
    }

    printf("beside others\n");
    {
        Talker alone(small), writes(small), reads(prompts[last]), also(prompts[second]);
        while (alone.piece()) {}
        alone.write(64, 1 << 30);
        while (writes.piece()) {}
        for (bool more = true; more;) {
            more = reads.piece();
            writes.write(64, 2);
            more = also.piece() || more;
        }
        Left is, its;
        reads.look(is); also.look(its);
        reads.finish(is); also.finish(its);
        writes.write(64, 1 << 30);
        check(same(is, right[last]) && same_words(is, right[last]), "a chat writes between the pieces, and another prompt in turns: all values as alone");
        check(same(its, right[second]) && same_words(its, right[second]), "the other prompt as alone");
        check(writes.stored == alone.stored && std::equal(alone.text.begin(), alone.text.begin() + alone.stored + 1, writes.text.begin()), "the chat that writes as alone");
    }

    // A piece that didn't count leaves values behind the chat's last token. Nobody reads them, but they lie in the block that is only partly full. So first OTHER tokens, where that block doesn't count, and
    // then as many as fill it: there every byte does. The first time it's given up after MIDDLE ms, when only the first layers have written anything, then behind 60% of the longest call, and then close to its end, where the draft reads
    for (int turn = 0, turns = 1; turn < turns; ++turn) {
        Talker t(prompts[last]);
        const bool first = mp_cut(e, 0, int(t.prompt.size()), 0) == int(t.prompt.size());
        printf("giving up in the %s piece\n", first ? "first" : "second");
        if (!first) t.piece();
        const int before = t.stored;
        static double began, gave_up, patience;
        patience = turn ? longest*(turn == 1 ? 0.6 : 0.97) : MIDDLE;
        began = now(); gave_up = 0;
        t.piece([](void *) -> int32_t { if (!gave_up && now() - began > patience) gave_up = now(); return gave_up > 0; });
        const double ended = now();
        if (gave_up) printf("  given up %.0f ms after the call began, and it ended %.1f ms later, %s\n", gave_up - began, ended - gave_up, t.stopped ? "and doesn't count" : "and counts");
        else printf("  the call ended %.0f ms after it began. Nobody was asked whether to stop, and it counts\n", ended - began);
        Left is;
        if (t.stopped) {
            check(mp_back(e, t.state.place, before), "the chat is where it was");
            turns = 3;
            const int goes_on = turn ? (before + OTHER + BLOCK - 1)/BLOCK*BLOCK - before : OTHER;
            const Ids rest = t.prompt;
            t.prompt.resize(size_t(before)); t.prompt.insert(t.prompt.end(), other.begin(), other.begin() + goes_on);
            while (t.piece()) {}
            t.look(is); t.finish(is);
            Talker fresh(rest);                                         // reads the same first piece as if more came, and then the other tokens
            if (before) fresh.piece();
            fresh.prompt = t.prompt;
            while (fresh.piece()) {}
            Left should;
            fresh.look(should); fresh.finish(should);
            if (t.prompt.size()%BLOCK) for (size_t k = 0; k < is.blocks.size(); ++k) {
                printf("  behind %zu tokens, kind %zu: %zu bytes differ in the block that is only partly full\n", t.prompt.size(), k, apart(is.blocks[k].back(), should.blocks[k].back()));
                is.blocks[k].back().clear(); should.blocks[k].back().clear();
            }
            printf("  goes on with %d other tokens, in %d pieces and %d without the one that was given up\n", goes_on, t.calls - 1, fresh.calls);
            check(fresh.calls == t.calls - 1 && same_words(is, should), "the answer and its rounds as if nobody had begun that piece");
            check(same(is, should), turn ? "every value, too" : "every value of the full blocks, too");
        } else {
            check(t.stored > before && (!before || !info.state || !mp_back(e, t.state.place, before)), "the chat is behind that piece and can't go back");
            while (t.piece()) {}
            t.look(is); t.finish(is);
            check(same(is, right[last]) && same_words(is, right[last]), "it goes on with the rest as if nobody had asked");
        }
        // Somebody else gets the memory
        t.prompt = prompts[0]; t.stored = t.count = t.rounds = 0; t.number += 1000;
        while (t.piece()) {}
        Left next;
        t.finish(next);
        check(same_words(next, right[0]), "a new chat on its memory writes the same answer");
    }
    printf("the longest call: %.0f ms. Nobody else gets the chip before it ends\n", longest);
    }

    if (two) {
        printf("a part of a piece is lost\n");
        setenv("CORE_FAULT", "turn", 1);
        auto * t = new Talker(prompts[last]);           // its memory can't be given back afterwards
        const int n = mp_cut(e, 0, int(t->prompt.size()), 0);
        t->text.assign(t->prompt.begin(), t->prompt.end()); t->text.resize(ROOM + 1);
        t->room(n);
        const mp_part p = t->part(1);
        mp_result r;
        double from = now();
        must(mp_read(e, &p, t->text.data(), n, int(t->prompt.size()) - n, 0, 0, nullptr, 0), "a piece");
        const int result = mp_wait(e, nullptr, nullptr, &r);
        double ms = now() - from;
        printf("  after %.0f ms: %s\n", ms, result == MP_OK ? "NO ERROR" : mp_error(e));
        check(result != MP_OK && ms < LIMIT_MS, "an error, and soon");
        check(mp_read(e, &p, t->text.data(), n, 0, 0, 0, nullptr, 0) != MP_OK && mp_round(e, &p, 1, nullptr, 0) != MP_OK, "every later call fails, too");
        from = now();
        mp_close(e);
        ms = now() - from;
        printf("  closed after %.0f ms\n", ms);
        check(ms < LIMIT_MS, "and it closes");
        unsetenv("CORE_FAULT");
    } else mp_close(e);

    if (failing) {
        printf("the Neural Engine fails twice at a product\n");
        open();
        setenv("CORE_FAULT", "product", 1);
        {
            Talker t(prompts[hurt]);
            const Left is = whole(t);
            unsetenv("CORE_FAULT");
            mp_about(e, &info);
            printf("  %zu tokens in %.1f ms, %d calls instead of %d, pieces of at most %d from then on\n", prompts[hurt].size(), is.ms, t.calls, calls[hurt], info.piece);
            check(info.piece <= WIDEST && ((moe && calls[hurt] < 2) || t.calls > calls[hurt]), "the GPU reads alone from then on, also the rest of this prompt");
            check(same(is, right[prompts.size()]) && same_words(is, right[prompts.size()]), "every value and the answer as from the model directly with the same fault");
            check(!same(is, right[hurt], false), "the values aren't those without a fault");
            const Left & alone = right[prompts.size() + 2];
            if (moe) printf("  as read by the GPU alone from the start: %s\n", same(is, alone, false) ? "yes" : "no, as the processor calculated a product");
            else check(same(is, alone) && same_words(is, alone), "every value and the answer as read by the GPU alone from the start");
            Talker behind(prompts[next]);
            const Left then = whole(behind);
            check(same(then, right[prompts.size() + 1]) && same_words(then, right[prompts.size() + 1]), "the next prompt, too");
            if (!moe) {
                setenv("CORE_NEURAL_REST", "0", 1);         // as if the ten minutes were over
                mp_about(e, &info);
                check(info.piece > WIDEST, "after its rest the Neural Engine gets another try");
                Talker later(prompts[hurt]);
                const Left good = whole(later);
                check(same(good, right[hurt]) && same_words(good, right[hurt]), "and then every value and the answer are as before the fault");
                unsetenv("CORE_NEURAL_REST");
            }
        }
        mp_close(e);
    }
    printf("%s\n", bad ? "NOT GOOD" : "good");
    return bad;
} }
