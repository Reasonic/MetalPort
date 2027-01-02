"""The store for chats of our own engine: a made-up chip writes a stamp of the text before it into every row, and checks each row that it may see.

Recordings in tests/core_chats/*.txt: what a random run did, and what the store said. A store in any language has to carry out the actions
and give the same answers and states. CORE_CHATS_WRITE=1 writes them anew. One line for each action, `->` before the answer:
  chats 1 tokens 8 kinds 8/0 16/20 24/20     tokens of a block, then for each kind: bytes of a token / window
  engine LIMIT [FOLDER'S LIMIT, MODEL]       a new store. The one before it has ended, after its submissions. The folder stays
  open SALT IDS -> CHAT KEPT FORK            SALT -: none. Chats are numbered in the order in which they appear, files too
  room CHAT SENT ROWS -> ANSWER COPIES       ANSWER ready, later or never. A copy: kind/block/rows
  send CHAT SENT IDS                         one submission with the copies of the last room: it writes the rows of IDS. It runs later
  done N                                     the N oldest submissions have run. Here every row that they see must be right
  accept CHAT IDS, point CHAT FORK, rest CHAT, close CHAT, fix CHAT, clear, bound LIMIT -> HOLDS
  find SALT LEAST IDS -> FILE KEPT, load FILE KEPT -> DONE, write CHAT N -> DONE PARTS (stop says yes when it is asked for the Nth time after
                                             the first, -1: never. PARTS: how often it was asked), forget (all files)
  = TOTAL LEAVING CHAT/TOKENS/STATE/POINTS/BLOCKS...   the state, if it has changed. STATE: run, rest or fixed. POINTS: 16,42 and f before a fork.
                                             BLOCKS: for each kind, 1 for a block that is there
  files FILE/NUMBER/BYTES/TOKENS...          the files, the newest first, if they have changed
IDS: numbers, or @K:N and numbers: the first N of the Kth list in this recording. Row r holds, in its first 8 bytes, FNV-1a with 64 bits over
the tokens 0 to r, each as token + 1 in one step."""
import os
import re
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
HEAD = '#include "chats.h"\n#include <cstdio>\n#include <cstdlib>\n#include <deque>\n#include <fstream>\n#include <map>\n#include <random>\n#include <set>\n#include <sstream>\nusing namespace around;\n' + """
#define MUST(x) do { if (!(x)) { std::printf("line %d: %s\\n",__LINE__,#x); std::exit(1); } } while (0)
constexpr int TOKENS = 8, WINDOW = 20;
[[maybe_unused]] constexpr auto READY = Chats::Room::ready, LATER = Chats::Room::later, NEVER = Chats::Room::never;
// Kinds as Muse has them: everything, a window, and the draft's window. A row is a stamp for each kind.
const std::vector<Kind> KINDS{{8,0},{16,WINDOW},{24,WINDOW}};
struct Ground {                 // the system: gives memory, and notices what is given back wrongly
    std::set<void *> out;
    size_t bytes = 0, most = 0, limit;
    uint64_t next = 1;
    Ground(size_t n) : limit(n) {}
    Piece take(size_t n) { void * p = std::malloc(n); std::memset(p,0xEE,n); out.insert(p); bytes += n; most = std::max(most,bytes); MUST(bytes <= limit); return {p,next++,nullptr}; }
    void give(Piece p, size_t n) { MUST(out.erase(p.at)); std::memset(p.at,0xDD,n); std::free(p.at); bytes -= n; }
};
uint64_t stamp(const Chats::Ids & ids, int n) { uint64_t h = 1469598103934665603ull; for (int i = 0; i <= n; ++i) h = (h^uint64_t(ids[i]+1))*1099511628211ull; return h; }
uint64_t & row(const Chats::Block & b, int i) { return reinterpret_cast<uint64_t *>(static_cast<char *>(b.piece.at)+size_t(i)*KINDS[b.kind].bytes)[0]; }
// What was done, and what the store said
struct Trace {
    bool on = false;
    std::string text, state, files;
    std::vector<Chats::Ids> lists;
    void line(const std::string & s) { if (on) text += s+"\\n"; }
    void now(std::string & last, const std::string & s) { if (on && s != last) line(last = s); }
    std::string ids(const Chats::Ids & x) {
        if (!on) return "";
        size_t best = 0, at = 0;
        for (size_t i = 0; i < lists.size(); ++i) { const size_t n = std::mismatch(x.begin(),x.end(),lists[i].begin(),lists[i].end()).first-x.begin(); if (n > best) { best = n; at = i; } }
        std::string s;
        if (best > 3) s = " @"+std::to_string(at)+":"+std::to_string(best); else best = 0;
        for (size_t i = best; i < x.size(); ++i) s += " "+std::to_string(x[i]);
        lists.push_back(x);
        return s;
    }
} trace;
std::string str(int64_t n) { return std::to_string(n); }
std::string str(const std::string & salt) { return salt.empty() ? "-" : salt; }
struct Told : Chats {
    std::map<const Chat *,int> names;
    static inline int next = 0;
    using Chats::Chats;
    std::string name(const Chat & c) { return str(names.at(&c)); }
    void tell() {
        if (!trace.on) return;
        std::string s = "= "+str(total)+" "+str(leaving);
        std::map<const Chat *,int> now;
        for (auto & c : list) now[&c] = names.count(&c) ? names[&c] : next++;
        names.swap(now);
        for (auto & c : list) {
            s += " "+name(c)+"/"+str(c.length())+"/"+(c.fixed ? "fixed" : c.running ? "run" : "rest")+"/";
            for (size_t i = 0; i < c.points.size(); ++i) s += (i ? "," : "")+std::string(c.points[i].fork ? "f" : "")+str(c.points[i].at);
            for (auto & k : c.blocks) { s += "/"; for (auto & b : k) s += b ? "1" : "0"; }
        }
        trace.now(trace.state,s);
    }
    Opened open(const Ids & ids, const std::string & salt = "") {
        const auto what = trace.ids(ids);
        auto o = Chats::open(ids,salt);
        if (!trace.on) return o;
        if (!names.count(o.chat)) names[o.chat] = next++;
        trace.line("open "+str(salt)+what+" -> "+name(*o.chat)+" "+str(o.kept)+" "+str(o.fork));
        tell();
        return o;
    }
    Room room(Chat & c, int sent, int rows, std::vector<Copy> & copies) {
        const auto r = Chats::room(c,sent,rows,copies);
        std::string s = "room "+(trace.on ? name(c) : "")+" "+str(sent)+" "+str(rows)+" -> "+(r == Room::ready ? "ready" : r == Room::later ? "later" : "never");
        for (auto & x : copies) for (size_t k = 0; k < kinds.size(); ++k) for (size_t i = 0; i < c.blocks[k].size(); ++i) if (c.blocks[k][i] == x.to) s += " "+str(k)+"/"+str(i)+"/"+str(x.rows);
        trace.line(s);
        tell();
        return r;
    }
    template <class F> void did(const char * what, Chat & c, const std::string & more, F f) { const std::string n = trace.on ? name(c) : ""; f(); trace.line(what+(" "+n)+more); tell(); }
    void accept(Chat & c, const int32_t * ids, int n) { did("accept",c,trace.ids({ids,ids+n}),[&] { Chats::accept(c,ids,n); }); }
    void point(Chat & c, bool fork = false) { did("point",c,fork ? " 1" : " 0",[&] { Chats::point(c,fork); }); }
    void rest(Chat & c) { did("rest",c,"",[&] { Chats::rest(c); }); }
    void close(Chat & c) { did("close",c,"",[&] { Chats::close(c); }); }
    void fix(Chat & c) { did("fix",c,"",[&] { c.fixed = true; }); }
    void clear() { Chats::clear(); trace.line("clear"); tell(); }
    bool bound(size_t most) { const bool r = Chats::bound(most); trace.line("bound "+str(most)+" -> "+str(r)); tell(); return r; }
};
// One submission: copies, then rows behind `n` valid ones. It sees only what it was given when it was sent, and runs later.
struct Job {
    std::vector<Chats::Copy> copies;
    std::vector<std::vector<Chats::Held>> blocks;
    Chats::Ids ids;             // the text with the rows of this job
    int n;
    void run() {
        for (auto & c : copies) for (int i = 0; i < c.rows; ++i) row(*c.to,i) = row(*c.from,i);
        for (size_t k = 0; k < KINDS.size(); ++k) {
            for (int r = n; r < int(ids.size()); ++r) row(*blocks[k][r/TOKENS],r%TOKENS) = stamp(ids,r);
            for (int r = n; r < int(ids.size()); ++r)
                for (int s = KINDS[k].window ? std::max(0,r-KINDS[k].window+1) : 0; s <= r; ++s) {
                    MUST(s/TOKENS < int(blocks[k].size()) && blocks[k][s/TOKENS]);
                    MUST(row(*blocks[k][s/TOKENS],s%TOKENS) == stamp(ids,s));
                }
        }
    }
};
struct Chip {
    std::deque<Job> jobs;
    // `sent`: rows behind the text that are under way. Waits for the chip as long as that can help.
    Chats::Room send(Told & store, Chats::Chat & c, const Chats::Ids & more, const Chats::Ids & sent = {}) {
        std::vector<Chats::Copy> copies;
        for (Chats::Room r; (r = store.room(c,int(sent.size()),int(more.size()),copies)) != Chats::Room::ready;) {
            MUST(copies.empty());
            if (r == Chats::Room::never || jobs.empty()) return r;
            finish(1);
            store.tell();
        }
        trace.line("send "+(trace.on ? store.name(c) : "")+" "+str(sent.size())+trace.ids(more));
        push(c,more,sent,std::move(copies));
        return Chats::Room::ready;
    }
    void push(Chats::Chat & c, const Chats::Ids & more, const Chats::Ids & sent, std::vector<Chats::Copy> copies) {
        Job j;
        j.copies = std::move(copies);
        j.ids = c.ids; j.ids.insert(j.ids.end(),sent.begin(),sent.end()); j.n = int(j.ids.size()); j.ids.insert(j.ids.end(),more.begin(),more.end()); j.blocks = c.blocks;
        for (size_t k = 0; k < KINDS.size(); ++k) for (int r = j.n; r < int(j.ids.size()); ++r) MUST(c.blocks[k][r/TOKENS]->users == 1);
        jobs.push_back(std::move(j));
    }
    void finish(size_t n) { n = std::min(n,jobs.size()); if (n) trace.line("done "+str(n)); while (n-- && !jobs.empty()) { jobs.front().run(); jobs.pop_front(); } }
};
Chats make(Ground & g, size_t limit);
struct World {
    Ground ground;
    Told store;
    Chip chip;
    Chats::Room why = READY;    // the last answer about room
    World(size_t limit) : ground(limit), store(KINDS,TOKENS,limit,[this](size_t n) { return ground.take(n); },[this](Piece p, size_t n) { ground.give(p,n); }) {}
    ~World() { const bool on = trace.on; trace.on = false; chip.finish(chip.jobs.size()); trace.on = on; }
    void done(size_t n) { chip.finish(n); store.tell(); }
    // Reads a prompt in parts, and puts the point that others share and the one at its end. Returns the tokens that were kept, -1: no room.
    int read(const Chats::Ids & ids, const std::string & salt, int part, Chats::Chat ** out) {
        auto o = store.open(ids,salt);
        *out = o.chat;
        MUST(o.kept == o.chat->length() && o.kept < int(ids.size()) && store.usable(*o.chat,o.kept));
        for (int n = o.kept; n < int(ids.size());) {
            int to = std::min(int(ids.size()),n+part);
            if (o.fork > n && o.fork < to) to = o.fork;
            const Chats::Ids more(ids.begin()+n,ids.begin()+to);
            if ((why = chip.send(store,*o.chat,more)) != READY) { store.close(*o.chat); *out = nullptr; return -1; }
            store.accept(*o.chat,more.data(),int(more.size()));
            n = to;
            if (n == o.fork) store.point(*o.chat,true);
        }
        store.point(*o.chat);
        return o.kept;
    }
    void check() {
        std::set<const Chats::Block *> all;
        std::set<void *> places;
        for (auto & c : store.list) for (size_t k = 0; k < KINDS.size(); ++k) for (auto & b : c.blocks[k]) if (b && all.insert(b.get()).second) {
            int users = 0;
            for (auto & d : store.list) for (auto & x : d.blocks[k]) users += x == b;
            MUST(b->users == users && !b->leaving && places.insert(b->piece.at).second && ground.out.count(b->piece.at));
        }
        MUST(store.total == ground.bytes && store.total <= store.limit && store.leaving <= store.total);
        for (auto & c : store.list) { MUST(store.usable(c,c.length())); for (auto & p : c.points) MUST(store.usable(c,p.at)); }
    }
};
Chats::Ids text(int seed, int n) { std::mt19937 r(seed); Chats::Ids x(n); for (auto & t : x) t = r()%1000; return x; }
void begin_trace() { trace = {}; trace.on = true; Told::next = 0; std::string s = "chats 1 tokens "+str(TOKENS)+" kinds"; for (auto & k : KINDS) s += " "+str(k.bytes)+"/"+str(k.window); trace.line(s); }
void end_trace(const std::string & path) { std::ofstream(path) << trace.text; trace.on = false; }
Chats::Ids operator+(Chats::Ids a, const Chats::Ids & b) { a.insert(a.end(),b.begin(),b.end()); return a; }
"""


KEPT = Path(__file__).with_name("core_chats")
WRITE = os.environ.get("CORE_CHATS_WRITE") == "1"


def recording(name, tmp_path):
    """Where a random run writes its recording: beside the kept ones, or only for comparing with them."""
    KEPT.mkdir(exist_ok=True)
    return (KEPT if WRITE else tmp_path) / f"{name}.txt"


def same_recording(name, tmp_path):
    """The store's answers are those of the kept recording. The random numbers are the same in every C++ library, so a difference is a change of the store."""
    assert recording(name, tmp_path).read_text() == (KEPT / f"{name}.txt").read_text(), "the store behaves differently: if that is right, write the recordings anew"


def run(tmp_path, body, *args):
    (tmp_path / "a.cpp").write_text(HEAD.replace("#include <deque>", "#include <cstring>\n#include <deque>").replace("Chats make(Ground & g, size_t limit);\n", "") + body)
    subprocess.run(["clang++", "-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined", "-I", ROOT / "metalport/gguf/core", tmp_path / "a.cpp", "-o", tmp_path / "a"], check=True)
    r = subprocess.run([tmp_path / "a", *map(str, args)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr[-3000:]
    return r.stdout.split()


def test_a_later_question_copies_nothing_and_a_branch_only_its_last_block(tmp_path):
    out = run(tmp_path, """
int main() {
    World w(1 << 20);
    Chats::Chat * a, * b, * c;
    const auto system = text(1,60), question = text(2,30), answer = text(3,70), next = text(4,10);
    MUST(w.read(system+question,"",16,&a) == 0);
    for (int i = 0; i < 70; i += 7) { Chats::Ids some(answer.begin()+i,answer.begin()+i+7); MUST(w.chip.send(w.store,*a,some+text(9,3)) == READY); w.store.accept(*a,some.data(),7); }
    w.store.rest(*a); w.check();
    const size_t before = w.store.total;
    MUST(w.read(text(5,40),"",16,&b) == 0);             // another chat in between
    w.store.rest(*b); w.check();
    std::vector<Chats::Copy> none;
    MUST(w.read(system+question+answer+next,"",16,&a) == 160 && w.store.list.size() == 2);      // the whole chat was there
    w.store.rest(*a); w.check();
    MUST(w.read(system+question+next,"",16,&a) == 90 && w.store.list.size() == 2);      // without the answer: back to the prompt's end
    w.store.rest(*a); w.check();
    MUST(w.read(question,"",16,&c) == 0); w.store.rest(*c);
    MUST(w.read(system+question+next,"other",16,&c) == 0); w.store.rest(*c);            // another user shares nothing
    w.chip.finish(99); w.check();
    std::printf("%zu",before);
}""")
    # 160 tokens: 20 blocks of everything, and of the two windows only what the last prompt's end (90) and the chat's end see
    assert int(out[0]) >= 20*8*8 + (20 - (90 - 19)//8)*8*(16 + 24)


def test_a_fixed_beginning_is_shared_and_never_written_again(tmp_path):
    run(tmp_path, """
int main() {
    World w(1 << 20);
    Chats::Chat * a, * b;
    const auto start = text(1,19);
    MUST(w.read(start,"",64,&a) == 0);
    a->fixed = true; w.store.rest(*a);
    w.chip.finish(9);
    for (int i = 0; i < 5; ++i) {
        const size_t before = w.store.total;
        MUST(w.read(start+text(10+i,1+i),i%2 ? "x" : "",64,&b) == 19);
        // Two full blocks of each kind are shared, the third is a copy.
        for (size_t k = 0; k < KINDS.size(); ++k) MUST(b->blocks[k][0] == a->blocks[k][0] && b->blocks[k][1] == a->blocks[k][1] && b->blocks[k][2] != a->blocks[k][2]);
        MUST(w.store.total-before <= 48*TOKENS);
        w.check(); w.store.rest(*b); w.check();
    }
    w.chip.finish(9);
    w.store.clear();
    MUST(w.store.list.size() == 1 && w.store.list.front().length() == 19);
    w.check();
}""")


def test_the_second_chat_leaves_a_point_where_a_third_can_branch(tmp_path):
    run(tmp_path, """
int main() {
    World w(1 << 20);
    Chats::Chat * c;
    const auto system = text(1,300);
    MUST(w.read(system+text(2,100),"",64,&c) == 0); w.store.rest(*c);
    MUST(w.read(system+text(3,100),"",64,&c) == 0); w.store.rest(*c); w.check();        // its window there is gone, so it is read again
    for (int i = 0; i < 3; ++i) { MUST(w.read(system+text(4+i,100),"",64,&c) == 300); w.store.rest(*c); w.check(); }
}""")


def test_the_limit_makes_older_points_go_first_then_the_oldest_chat_and_waits_for_the_chip(tmp_path):
    run(tmp_path, """
int main() {
    World w(3200);                                      // 8 blocks of each kind are 3,072 bytes
    Chats::Chat * a, * b, * c;
    MUST(w.read(text(1,16),"",64,&a) == 0); w.store.rest(*a);
    MUST(w.read(text(2,16),"",64,&b) == 0); w.store.rest(*b);
    MUST(w.read(text(3,16),"",64,&c) == 0);
    w.check();
    MUST(w.chip.jobs.size() == 3 && w.store.list.size() == 3);
    MUST(w.read(text(4,24),"",64,&b) == 0);             // the chip still holds the blocks of the first chat, so this waited for it
    MUST(w.chip.jobs.size() < 4 && w.store.list.size() == 3 && w.store.list.front().ids == text(2,16));
    w.store.rest(*b); w.store.rest(*c); w.check();
    MUST(w.read(text(5,400),"",64,&b) == -1 && w.why == NEVER);     // 400 tokens of the first kind alone fill the limit
    w.check();
    MUST(w.read(text(5,80),"",72,&b) == -1 && w.why == NEVER);      // 72 rows at once need 3,456 bytes, whatever leaves
    w.check();
    MUST(w.read(text(5,80),"",64,&b) == 0); w.check();              // in parts they fit, because the windows' first blocks leave
    w.store.rest(*b);
    MUST(w.read(text(5,40),"",64,&b) == 0); w.check();
}""")


def test_room_says_later_while_another_chat_runs_and_never_when_only_the_limit_is_in_the_way(tmp_path):
    run(tmp_path, """
int main() {
    World w(3200);
    Chats::Chat * a, * b;
    MUST(w.read(text(1,40),"",64,&a) == 0);             // 5 blocks of the first kind and 3 of each window: 1,280 bytes. 48 tokens at once need 2,304
    MUST(w.read(text(2,48),"",64,&b) == -1 && w.why == LATER && w.store.list.size() == 1 && w.store.usable(*a,40));     // a running chat stays as it is
    w.check();
    w.store.rest(*a); MUST(w.store.resting() == 1);
    MUST(w.read(text(2,48),"",64,&b) == 0 && w.store.resting() == 0 && w.store.list.size() == 1); w.check();
}""")


def test_a_branch_while_rows_are_under_way_takes_nothing_from_them(tmp_path):
    run(tmp_path, """
int main() {
    World w(1 << 20);
    Chats::Chat * a, * b;
    const auto prompt = text(1,42), one = text(2,4), two = text(3,5), next = text(4,3);
    MUST(w.read(prompt,"",64,&a) == 0);
    MUST(w.chip.send(w.store,*a,one) == READY);         // the first round, not accepted yet
    b = w.store.open(prompt+next).chat;                 // now the block with the first round's rows belongs to two chats
    MUST(b != a && b->length() == 42);
    MUST(w.chip.send(w.store,*a,two,one) == READY);     // the second round stands on the first one
    MUST(w.chip.jobs.back().copies.size() == KINDS.size() && w.chip.jobs.back().copies[0].rows == 42%TOKENS+4);
    MUST(w.chip.send(w.store,*b,next) == READY && w.chip.jobs.back().copies.empty());       // the old block is its own by now
    w.store.accept(*b,next.data(),3);
    w.chip.finish(99);
    w.store.accept(*a,one.data(),4); w.store.accept(*a,two.data(),2); w.check();
    MUST(w.chip.send(w.store,*a,next) == READY); w.store.accept(*a,next.data(),3);
    w.store.rest(*a); w.store.rest(*b); w.chip.finish(99); w.check();
}""")


def test_a_stopped_answer_goes_on_from_its_middle(tmp_path):
    run(tmp_path, """
int main() {
    World w(1 << 20);
    Chats::Chat * a, * b;
    const auto prompt = text(1,50), answer = text(2,37);
    MUST(w.read(prompt,"",64,&a) == 0 && w.chip.send(w.store,*a,answer) == READY);
    w.store.accept(*a,answer.data(),37); a->learned = {1,2};
    w.store.rest(*a); w.check();                        // no point at this place
    MUST(w.read(prompt+answer+text(3,9),"",64,&b) == 87 && b == a && b->learned.size() == 2); w.check();
}""")


def test_a_lower_limit_holds_at_once_and_what_the_chip_has_goes_when_it_is_done(tmp_path):
    run(tmp_path, """
int main() {
    World w(20000);
    Chats::Chat * a, * b, * c;
    MUST(w.read(text(1,48),"",64,&a) == 0); w.store.rest(*a);
    MUST(w.read(text(2,48),"",64,&b) == 0); w.store.rest(*b);
    w.chip.finish(9);
    MUST(w.read(text(3,48),"",64,&c) == 0);             // this one runs, and the chip isn't done with it
    w.store.bound(2304);
    MUST(w.store.list.size() == 1 && w.store.usable(*c,48) && w.store.total-w.store.leaving <= 2304);
    w.store.rest(*c);
    MUST(!w.store.bound(0) && w.store.list.empty() && w.store.total == 2304 && w.store.leaving == 2304);
    w.chip.finish(9);
    MUST(!w.store.total && !w.ground.bytes && w.store.bound(0));
    MUST(w.store.bound(20000) && w.read(text(4,48),"",64,&a) == 0); w.check();
}""")


def test_memory_that_the_system_refuses_is_asked_for_again(tmp_path):
    run(tmp_path, """
int main() {
    Ground g(1 << 20);
    size_t most = 1600;                                 // the system has less than the limit
    std::vector<Chats::Copy> copies;
    {
        Chats s(KINDS,TOKENS,1 << 20,[&](size_t n) { return g.bytes+n > most ? Piece{} : g.take(n); },[&](Piece p, size_t n) { g.give(p,n); });
        const auto t = text(1,32);
        auto & a = *s.open(t).chat;
        MUST(s.room(a,0,32,copies) == READY && g.bytes == 1536);
        s.accept(a,t.data(),32);
        auto & b = *s.open(text(2,32)).chat;
        MUST(s.room(b,0,32,copies) == LATER && b.blocks[0].empty() && s.total == g.bytes);      // the other chat still runs
        s.rest(a);
        MUST(s.room(b,0,32,copies) == READY && s.list.size() == 1);
        MUST(s.room(b,32,8,copies) == LATER);
        s.accept(b,text(2,32).data(),32); s.rest(b); s.close(b);
        auto & c = *s.open(text(3,48)).chat;
        MUST(s.room(c,0,48,copies) == NEVER && s.total == g.bytes);
    }
    MUST(!g.bytes && copies.empty());
}""")


@pytest.mark.parametrize("limit", [3200, 6000, 20000, 200000])
def test_random_chats_see_only_their_own_text(tmp_path, limit):
    """Openings, branches, cuts, guesses that fail, parts sent ahead, and a chip that is late. Every row that a job sees must be of its own text."""
    out = run(tmp_path, """
int main(int, char ** v) {
    size_t kept = 0, asked = 0, full = 0, branches = 0, most = 0, beside = 0, opened = 0, lower = 0;
    for (int seed = 0; seed < 150; ++seed) {
        const bool record = seed == 4;
        if (record) { begin_trace(); trace.line(std::string("engine ")+v[1]); }
        World w(std::atol(v[1]));
        std::mt19937 r(seed);
        const auto up_to = [&](int n) { return int(r()%n); };
        std::vector<Chats::Ids> talks;
        std::vector<Chats::Chat *> running;
        const auto begin = text(77,13+seed%9);
        if (seed%3) { Chats::Chat * f; if (w.read(begin,"",64,&f) >= 0) { w.store.fix(*f); w.store.rest(*f); } }
        for (int step = 0; step < 120; ++step) {
            const int what = up_to(10);
            if (what < 4 && running.size() < 2) {       // a question: in an old chat, perhaps from an earlier place on, or in a new one
                Chats::Ids ids = talks.empty() || !up_to(4) ? begin : talks[up_to(int(talks.size()))];
                if (up_to(3) == 0) ids.resize(std::max<size_t>(1,ids.size()-up_to(int(ids.size()))));
                ids = ids+text(up_to(50),1+up_to(up_to(5) ? 20 : 300));
                const size_t before = w.store.list.size();
                Chats::Chat * c;
                const int n = w.read(ids,up_to(8) ? "" : "other",1+up_to(40),&c);
                ++asked;
                if (n < 0) { ++full; continue; }
                kept += n > 0; branches += n > 0 && w.store.list.size() > before;
                running.push_back(c);
            } else if (what < 8 && !running.empty()) {  // an answer: guesses are sent, some of them count
                Chats::Chat & c = *running[up_to(int(running.size()))];
                const auto more = text(step*1000+seed,1+up_to(12)), behind = text(step*1000+seed+500,1+up_to(12));
                if (w.chip.send(w.store,c,more) != READY) continue;
                bool two = false;
                if (up_to(2)) {                         // a second round on top of the first, perhaps after another chat began like this one
                    Chats::Chat * d = nullptr;
                    const auto other = text(step,3);
                    const int how = up_to(3);           // it has read its question already, or has only been opened
                    if (how == 0 && w.read(c.ids+other,"",64,&d) >= 0) { MUST(d != &c); ++beside; w.store.rest(*d); }
                    if (how == 1 && (d = w.store.open(c.ids+other).chat)->length() == c.length()) { MUST(d != &c); ++opened; }
                    two = w.chip.send(w.store,c,behind,more) == READY;
                    if (how == 1) {
                        const Chats::Ids rest(w.store.usable(*d,d->length()) && d->length() == c.length() ? other : Chats::Ids{});
                        if (!rest.empty() && w.chip.send(w.store,*d,rest) == READY) { w.store.accept(*d,rest.data(),3); w.store.point(*d); w.store.rest(*d); } else w.store.close(*d);
                    }
                }
                if (up_to(2)) w.done(w.chip.jobs.size());
                const int right = up_to(3) ? up_to(int(more.size())+1) : int(more.size());
                w.store.accept(c,more.data(),right);
                if (two && right == int(more.size())) w.store.accept(c,behind.data(),up_to(int(behind.size())+1));
            } else if (what == 8 && !running.empty()) {
                const int i = up_to(int(running.size()));
                talks.push_back(running[i]->ids);
                if (up_to(6)) w.store.rest(*running[i]); else w.store.close(*running[i]);
                running.erase(running.begin()+i);
            } else if (what == 9) {
                if (!up_to(6)) w.store.clear();
                if (!up_to(4)) {                        // another limit for a while
                    const bool held = w.store.bound(w.ground.limit/(1+up_to(4)));
                    MUST(held == (w.store.total <= w.store.limit));
                    if (!held) { w.done(w.chip.jobs.size()); ++lower; }
                    if (w.store.total > w.store.limit) { MUST(!w.store.resting()); w.store.bound(w.ground.limit); }
                }
                w.done(up_to(4));
            }
            w.check();
        }
        most = std::max(most,w.ground.most);
        if (record) end_trace(v[2]);
    }
    std::printf("%zu %zu %zu %zu %zu %zu %zu %zu",asked,kept,branches,full,most,beside,opened,lower);
}""", limit, recording(f"random-{limit}", tmp_path))
    asked, kept, branches, full, most, beside, opened, lower = map(int, out)
    print(f"{asked} questions, {kept} went on from text that was there, {branches} of them as a branch, {full} did not fit, at most {most} of {limit} bytes, {beside} + {opened} branches while rows were under way, {lower} times the chip held more than a new limit")
    same_recording(f"random-{limit}", tmp_path)
    assert most <= limit and kept > asked/5 and branches > 20 and beside > 100 and opened > 100
    assert full == 0 if limit == 200000 else most > limit*0.8


def test_the_rare_cases_are_recorded_too(tmp_path):
    """What random runs seldom meet: a fixed beginning, forks, more prompts than points, a branch while rows are under way, a stopped answer, new limits."""
    run(tmp_path, """
int main(int, char ** v) {
    begin_trace(); trace.line("engine 30000");
    World w(30000);
    Chats::Chat * a, * b, * f;
    const auto start = text(1,19), system = text(2,300), one = text(3,42);
    MUST(w.read(start,"",64,&f) == 0); w.store.fix(*f); w.store.rest(*f); w.done(9);
    for (int i = 0; i < 3; ++i) { MUST(w.read(start+text(10+i,5),i ? "x" : "",64,&b) == 19); w.store.rest(*b); }
    for (int i = 0; i < 4; ++i) { MUST(w.read(system+text(20+i,30),"",64,&b) == (i < 2 ? 0 : 300)); w.store.rest(*b); w.done(2); }     // the second leaves the fork
    auto talk = one;                                    // five prompts in one chat, then back by one, and by more than it can
    std::vector<int> ends;
    for (int i = 0; i < 5; ++i) { MUST(w.read(talk,"",64,&a) == (i ? int(talk.size())-9 : 0)); ends.push_back(int(talk.size())); const auto said = text(30+i,6); MUST(w.chip.send(w.store,*a,said) == READY); w.store.accept(*a,said.data(),4); talk = a->ids+text(40+i,9); w.store.rest(*a); }
    w.done(99);
    const auto back = [&](int n) { return Chats::Ids(talk.begin(),talk.begin()+n); };
    MUST(w.read(back(ends[3])+text(50,7),"",64,&a) == ends[3]); w.store.rest(*a);
    MUST(w.read(back(ends[0])+text(51,7),"",64,&a) < ends[0]+1); w.store.rest(*a);
    w.store.clear(); w.done(99);
    MUST(w.read(one,"",64,&a) == 0 && w.chip.send(w.store,*a,text(60,4)) == READY);
    b = w.store.open(one+text(61,3)).chat;              // a branch between two rounds
    MUST(w.chip.send(w.store,*a,text(62,5),text(60,4)) == READY && w.chip.send(w.store,*b,text(61,3)) == READY);
    w.store.accept(*b,text(61,3).data(),3); w.done(99);
    w.store.accept(*a,text(60,4).data(),4); w.store.accept(*a,text(62,5).data(),2);
    MUST(!w.store.bound(1000)); w.store.rest(*b); w.store.bound(4000); w.store.rest(*a);                 // stopped in its middle
    MUST(w.read(one+text(60,4)+Chats::Ids(1,text(62,5)[0]),"",64,&a) == 46); w.store.close(*a); w.store.bound(30000);
    MUST(w.read(text(70,3000),"",2000,&b) == -1 && w.why == NEVER);
    w.store.clear(); w.done(99); w.check();
    end_trace(v[1]);
}""", recording("cases", tmp_path))
    same_recording("cases", tmp_path)


def test_the_recordings_contain_every_situation():
    text = "".join(f.read_text() for f in KEPT.glob("*.txt"))
    for what in (r"/\d+,\d+/", r"/[\d,]*f\d", "/fixed/", " -> later", " -> never", r" -> ready \d", r"^send \d+ [1-9]", r"^open x ", r"^open - .* -> \d+ \d+ [1-9]", "^clear", r"^bound \d+ -> 0", r"^bound \d+ -> 1",
                 "^close", r"^point \d+ 1", r"^load \d+ \d+ -> 1", r"^write \d+ -?\d+ -> 0", r"^write \d+ -?\d+ -> 1", r"^find .* -> -", r"^find .* -> \d"):
        assert re.search(what, text, re.M), what


REPLAY = """
// Carries out the actions of a recording, and nothing else of it. What comes out must be the recording again.
template <class W, class Make> void replay(const std::string & path, Make make) {
    std::ifstream in(path);
    std::unique_ptr<W> w;
    std::string l;
    std::getline(in,l);
    begin_trace();
    MUST(l+"\\n" == trace.text);
    std::map<std::string,Chats::Ids> last;
    std::vector<Chats::Copy> copies;
    while (std::getline(in,l)) {
        std::istringstream s(l.substr(0,l.find(" -> ")));
        std::string what, x;
        s >> what;
        const auto number = [&] { int64_t n; MUST(bool(s >> n)); return n; };
        const auto ids = [&] { Chats::Ids r; while (s >> x) { if (x[0] == '@') { const size_t c = x.find(':'); const auto & o = trace.lists.at(std::stoi(x.substr(1))); r.assign(o.begin(),o.begin()+std::stoi(x.substr(c+1))); } else r.push_back(std::stoi(x)); } return r; };
        const auto chat = [&]() -> Chats::Chat & { const int n = int(number()); for (auto & i : w->store.names) if (i.second == n) return *const_cast<Chats::Chat *>(i.first); MUST(!"an unknown chat"); std::abort(); };
        if (what == "=" || what == "files") continue;
        if (what == "engine") { w.reset(); trace.line(l); w = make(s); }
        else if (what == "open") { s >> x; const std::string salt = x == "-" ? "" : x; w->store.open(ids(),salt); }
        else if (what == "room") { auto & c = chat(); const int sent = int(number()); copies.clear(); w->store.room(c,sent,int(number()),copies); }
        else if (what == "send") {
            auto & c = chat(); const size_t sent = number(); const auto more = ids();
            trace.line("send "+w->store.name(c)+" "+str(sent)+trace.ids(more));
            Chats::Ids before;          // sent before and not accepted yet: the end of the last submission of this chat
            auto & all = last[w->store.name(c)];
            if (sent) { MUST(all.size() == c.ids.size()+sent && std::equal(c.ids.begin(),c.ids.end(),all.begin())); before.assign(all.end()-sent,all.end()); }
            all = c.ids; all.insert(all.end(),before.begin(),before.end()); all.insert(all.end(),more.begin(),more.end());
            w->chip.push(c,more,before,std::move(copies)); copies.clear();
        }
        else if (what == "done") w->done(number());
        else if (what == "accept") { auto & c = chat(); const auto i = ids(); w->store.accept(c,i.data(),int(i.size())); }
        else if (what == "point") { auto & c = chat(); w->store.point(c,number()); }
        else if (what == "rest") w->store.rest(chat());
        else if (what == "close") w->store.close(chat());
        else if (what == "fix") w->store.fix(chat());
        else if (what == "clear") w->store.clear();
        else if (what == "bound") w->store.bound(number());
        else w->other(what,s,chat,ids);
    }
    w.reset();
    std::ifstream again(path);
    const std::string want((std::istreambuf_iterator<char>(again)),{});
    if (want == trace.text) { std::printf("%d\\n",int(std::count(want.begin(),want.end(),'\\n'))); return; }
    std::istringstream a(want), b(trace.text);
    std::string p, q;
    for (int i = 1; std::getline(a,p); ++i) { q.clear(); std::getline(b,q); if (p != q) { std::printf("%s, line %d\\nwanted %s\\ngot    %s\\n",path.c_str(),i,p.c_str(),q.c_str()); std::exit(1); } }
    std::exit(1);
}
"""


def test_recordings_can_be_replayed(tmp_path):
    """Only the actions in the text file are used, as another program would do it."""
    kept = sorted(KEPT.glob("random-*.txt")) + [KEPT / "cases.txt"]
    assert len(kept) == 5
    out = run(tmp_path, REPLAY + """
struct Plain : World { using World::World; template <class... A> void other(const std::string & what, A && ...) { std::printf("unknown action %s\\n",what.c_str()); std::exit(1); } };
int main(int n, char ** v) { for (int i = 1; i < n; ++i) replay<Plain>(v[i],[](std::istringstream & s) { size_t limit; s >> limit; return std::make_unique<Plain>(limit); }); }""", *kept)
    assert min(map(int, out)) > 100
