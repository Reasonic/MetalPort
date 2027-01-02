"""Files for the chats of our own engine, with the made-up chip of test_core_chats: every row that comes back from a file must be of its own text."""
import gzip
import stat

import pytest

from test_core_chats import KEPT, REPLAY, WRITE, recording, run, same_recording

FILES = '#include "chat_files.h"\n' + """
const auto never = [] { return false; };
struct ToldFiles : ChatFiles {  // for recordings, see test_core_chats.py
    static inline std::map<std::string,int> names;
    Told & told;
    explicit ToldFiles(Told & s) : ChatFiles(s), told(s) {}
    std::string name(const std::string & file) { return str(names.emplace(file,int(names.size())).first->second); }
    void tell() {
        if (!trace.on) return;
        std::string s = "files";
        for (auto i = list.rbegin(); i != list.rend(); ++i) name(i->name);
        for (auto & f : list) s += " "+name(f.name)+"/"+str(f.number)+"/"+str(f.bytes)+"/"+str(f.ids.size());
        told.tell();
        trace.now(trace.files,s);
    }
    std::list<File>::iterator find(const Chats::Ids & ids, const std::string & salt, int least, int & kept) {
        const auto i = ChatFiles::find(ids,salt,least,kept);
        if (trace.on) { const auto x = trace.ids(ids); trace.line("find "+str(salt)+" "+str(least)+x+" -> "+(i == list.end() ? "-" : name(i->name))+" "+str(kept)); }
        return i;
    }
    bool load(std::list<File>::iterator i, int kept) { const auto f = i->name; const bool r = ChatFiles::load(i,kept); if (trace.on) trace.line("load "+name(f)+" "+str(kept)+" -> "+str(r)); tell(); return r; }
    // after: stop says yes when it is asked for that time, counted from 0. parts: how often it was asked
    bool write(Chats::Chat & c, int after, int & parts) {
        parts = 0;
        const bool r = ChatFiles::write(c,[&] { return parts++ == after; });
        if (trace.on) trace.line("write "+told.name(c)+" "+str(after)+" -> "+str(r)+" "+str(parts));
        tell();
        return r;
    }
    using ChatFiles::write;
    void clear() { ChatFiles::clear(); trace.line("forget"); tell(); }
};
struct Shop : World {           // an engine with files
    ToldFiles files;
    Shop(const std::string & folder, size_t limit = 1 << 20, uint64_t most = 1 << 30, const char * model = "m") : World(limit), files(store) {
        trace.line("engine "+str(limit)+" "+str(most)+" "+model);
        files.use(folder,most,model);
        files.tell();
    }
    // As the worker does it: what memory has, or a file if that has more, then the rest of the prompt.
    int ask(const Chats::Ids & ids, const std::string & salt = "", Chats::Chat ** out = nullptr, int part = 64) {
        int kept;
        if (const auto i = files.find(ids,salt,store.known(ids,salt),kept); i != files.list.end()) { if (files.load(i,kept)) { MUST(store.known(ids,salt) >= kept); ++loaded; } }
        Chats::Chat * c;
        const int n = read(ids,salt,part,&c);
        if (out) *out = c;
        return n;
    }
    bool save() {               // all that rest, newest first, while the chip has nothing to do
        chip.finish(chip.jobs.size());
        std::vector<Chats::Chat *> all;
        for (auto & c : store.list) if (!c.running && !c.fixed) all.push_back(&c);
        std::sort(all.begin(),all.end(),[](auto * a, auto * b) { return a->used > b->used; });
        for (auto * c : all) if (!files.write(*c,never)) return false;
        return true;
    }
    int loaded = 0;
};
"""


def files(tmp_path, body, *args):
    return run(tmp_path, FILES + body, tmp_path / "chats", *args)


def test_a_chat_outlives_the_engine_and_a_longer_one_only_adds_to_its_file(tmp_path):
    files(tmp_path, """
int main(int, char ** v) {
    const auto one = text(1,100), two = one+text(2,60), three = two+text(3,30);
    Chats::Chat * c;
    std::vector<std::vector<uint64_t>> at;
    {
        Shop s(v[1]);
        MUST(s.ask(one,"me",&c) == 0); c->learned = {3,4}; s.store.rest(*c); MUST(s.save() && s.files.list.size() == 1);
        at = s.files.list.front().at;
        MUST(s.ask(two,"me",&c) == 100 && !s.loaded); s.store.rest(*c); MUST(s.save() && s.files.list.size() == 1);
        for (int i = 0; i < 12; ++i) MUST(s.files.list.front().at[0][i] == at[0][i]);       // the full blocks of everything stay where they are
        MUST(s.files.list.front().at[0][12] != at[0][12]);                                  // the one that was not full has more rows now
        const auto bytes = s.files.list.front().bytes;
        MUST(s.save() && s.files.list.front().number == 2 && s.files.list.front().bytes == bytes);          // nothing new: nothing is written
    }
    Shop s(v[1]);
    MUST(s.files.list.size() == 1 && s.ask(three,"you") == 0 && !s.loaded);                 // another user's request does not get it
    MUST(s.ask(three,"me",&c) == 160 && s.loaded == 1 && c->learned.size() == 2);
    s.store.rest(*c); s.check(); MUST(s.save());
    Shop t(v[1]);
    MUST(t.ask(two+text(9,20),"me",&c) == 160 && t.loaded == 1);                            // the last question asked anew: back to the end of the prompt before
    t.chip.finish(9); t.check();
}""")
    folder = tmp_path / "chats"
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700 and all(stat.S_IMODE(f.stat().st_mode) == 0o600 for f in folder.iterdir())


def test_a_question_stops_the_writing_anywhere_and_the_old_file_stays_whole(tmp_path):
    out = files(tmp_path, """
int main(int, char ** v) {
    int parts = 0;
    for (int stop = 0;; ++stop) {
        const auto one = text(stop,100), two = one+text(99,60);
        Chats::Chat * c;
        bool done;
        const std::string folder = std::string(v[1])+std::to_string(stop);
        {
            Shop s(folder);
            MUST(s.ask(one,"",&c) == 0); s.store.rest(*c);
            int n = 0;
            s.chip.finish(9);
            const bool first = s.files.write(*c,[&] { return n++ == stop; });
            MUST(first == !s.files.list.empty() && (first || !c->written));
            MUST(s.save() && s.files.list.size() == 1);
            MUST(s.ask(two,"",&c) == 100); s.store.rest(*c); s.chip.finish(9);
            n = 0;
            done = s.files.write(*c,[&] { return n++ == stop; });
            if (done) parts = n;
        }
        Shop s(folder);
        MUST(s.files.list.size() == 1 && s.files.list.front().number == (done ? 2 : 1));
        MUST(s.ask(two+text(5,9),"",&c) == (done ? 160 : 100) && s.loaded == 1); s.chip.finish(9); s.check();
        if (done) break;
    }
    std::printf("%d",parts);
}""")
    assert int(out[0]) > 10         # so many places where it can stop


def test_two_engines_use_one_folder(tmp_path):
    files(tmp_path, """
int main(int, char ** v) {
    const auto one = text(1,100);
    Chats::Chat * a, * b;
    Shop s(v[1]);
    MUST(s.ask(one,"",&a) == 0); s.store.rest(*a); MUST(s.save());
    Shop t(v[1]);
    MUST(t.ask(one+text(2,40),"",&b) == 100 && t.loaded == 1); t.store.rest(*b); MUST(t.save() && t.files.list.size() == 1);
    MUST(s.ask(one+text(3,40),"",&a) == 100); s.store.rest(*a); MUST(s.save());             // the other one has changed the file: a new one
    Shop u(v[1]);
    MUST(u.files.list.size() == 2);
    MUST(u.ask(one+text(2,40)+text(4,5)) == 140 && u.ask(one+text(3,40)+text(4,5)) == 140 && u.loaded == 2); u.chip.finish(9); u.check();
    Shop x(v[1]);
    u.files.clear();
    for (auto & q : u.store.list) q.running = false;
    MUST(u.save() && u.files.list.empty() && std::filesystem::is_empty(v[1]));              // and what memory still has is not written again
    MUST(x.ask(one+text(2,41)) == 0 && !x.loaded);                  // deleted by the other one
    {
        Shop y(v[1]);
        MUST(y.ask(one,"",&b) == 0); y.store.rest(*b); MUST(y.save());
        const int fd = open((y.files.folder/y.files.list.front().name).c_str(),O_RDWR);
        MUST(!flock(fd,LOCK_EX|LOCK_NB));
        int kept;
        y.store.clear();
        MUST(!y.files.load(y.files.find(one+one,"",0,kept),kept) && y.store.list.empty());  // it is being written
        close(fd);
        MUST(y.ask(one+one) == 100);
    }
}""")


def test_files_of_others_stay_and_links_are_not_followed(tmp_path):
    folder = tmp_path / "chats"
    folder.mkdir(mode=0o755)
    for name in ("letter.txt", "film.part"):
        (folder / name).write_text("mine")
    (folder / "0123.mpchat.part").write_text("from an engine that was killed")
    (folder / "broken.mpchat").write_bytes(b"MPchat02" + bytes(5000))
    outside = tmp_path / "outside"
    outside.write_text("do not touch")
    (folder / "link.mpchat").symlink_to(outside)
    (folder / "folder.mpchat").mkdir()
    files(tmp_path, """
int main(int, char ** v) {
    Chats::Chat * c;
    {
        Shop s(v[1]);
        MUST(s.files.list.size() == 1 && !s.files.list.front().number);             // broken: only its size counts
        MUST(s.ask(text(1,100),"",&c) == 0); s.store.rest(*c); MUST(s.save());
    }
    Shop s(v[1],1 << 20,1 << 30,"another build");
    MUST(s.files.list.size() == 2 && s.ask(text(1,100)+text(2,5)) == 0 && !s.loaded);
    s.files.clear();
}""")
    assert sorted(f.name for f in folder.iterdir()) == ["film.part", "folder.mpchat", "letter.txt", "link.mpchat"]
    assert outside.read_text() == "do not touch" and stat.S_IMODE(folder.stat().st_mode) == 0o755


def test_the_folder_stays_within_its_limit_and_the_oldest_go(tmp_path):
    files(tmp_path, """
uint64_t size(const std::string & folder) { uint64_t n = 0; for (const auto & e : std::filesystem::directory_iterator(folder)) n += e.file_size(); return n; }
int main(int, char ** v) {
    const uint64_t most = 4 << 20;                      // a block takes a page of 16,384 bytes here
    Chats::Chat * c;
    size_t count = 0;
    {
        Shop s(v[1],1 << 20,most);
        for (int i = 0; i < 20; ++i) {
            MUST(s.ask(text(i,100),"",&c) == 0); s.store.rest(*c); s.chip.finish(9);
            MUST(s.files.write(*c,[&] { MUST(size(v[1]) <= most); return false; }) && size(v[1]) <= most);
            MUST(s.ask(text(0,100)+text(50+i,3),"",&c) == 100); s.store.close(*c);          // comes from its file every time
        }
        count = s.files.list.size();
        MUST(count > 3 && count < 20);
        MUST(s.ask(text(77,3000),"",&c) == 0); s.store.rest(*c); MUST(s.save() && c->written && s.files.list.size() == count);      // too long for the folder
    }
    Shop s(v[1],1 << 20,most);
    MUST(s.files.list.size() == count && s.ask(text(19,101)) == 100 && s.ask(text(1,101)) == 0);
    MUST(s.ask(text(0,101)) == 100);                    // the first one of all, but used until the end
    Shop t(v[1],1 << 20,most/2);                        // a smaller limit holds from the start
    MUST(t.files.list.size() < count && size(v[1]) <= most/2);
}""")


def test_damaged_files_are_refused_or_still_right(tmp_path):
    out = files(tmp_path, """
#include <fstream>
int main(int, char ** v) {
    Chats::Chat * c;
    const auto ids = text(1,100)+text(2,40);
    std::string good, name;
    {
        Shop s(v[1]);
        MUST(s.ask(text(1,100),"",&c) == 0); s.store.rest(*c); MUST(s.save());
        MUST(s.ask(ids,"",&c) == 100); s.store.rest(*c); MUST(s.save());
        name = s.files.folder/s.files.list.front().name;
        std::ifstream f(name,std::ios::binary); good.assign(std::istreambuf_iterator<char>(f),{});
        int refused = 0, used = 0;
        std::mt19937 r(7);
        const auto & now = s.files.list.front();
        for (int i = 0; i < 600; ++i) {
            auto bad = good;
            if (i%3 == 0) bad.resize(r()%bad.size());
            else for (int k = 0; k < 1+i%5; ++k) bad[i%3 == 1 ? (r()%2)*4096+r()%sizeof(ChatFiles::Head) : now.index_at+r()%now.index_bytes] ^= 1+r()%255;
            { std::ofstream o(name,std::ios::binary|std::ios::trunc); o.write(bad.data(),bad.size()); }
            Shop t(v[1]);
            const int n = t.ask(ids+text(3,5));
            MUST(n == 0 || n == 100 || n == 140);       // the version before is still whole when only the new head is broken
            (n ? used : refused) += 1;
            t.chip.finish(9); t.check();
        }
        std::printf("%d %d",refused,used);
    }
}""")
    refused, used = map(int, out)
    assert refused > 300 and used > 20


@pytest.mark.parametrize("limit", [6000, 40000])
def test_random_chats_over_many_restarts(tmp_path, limit):
    """Little memory, a small folder, questions that go on, go back or begin anew, writing that is interrupted, and engines that end at any time."""
    out = files(tmp_path, """
int main(int, char ** v) {
    size_t asked = 0, kept = 0, loaded = 0, stopped = 0, starts = 0;
    for (int seed = 0; seed < 25; ++seed) {
        std::mt19937 r(seed);
        const auto up_to = [&](int n) { return int(r()%n); };
        const std::string folder = std::string(v[1])+std::to_string(seed);
        const bool record = seed == 3;
        if (record) { begin_trace(); ToldFiles::names.clear(); }
        std::vector<Chats::Ids> talks{text(seed,40)};
        for (int start = 0; start < (record ? 4 : 8); ++start, ++starts) {
            Shop s(folder,std::atol(v[2]),3 << 20);
            for (int step = 0; step < 12; ++step) {
                auto ids = talks[up_to(int(talks.size()))];
                if (!up_to(4)) ids.resize(1+up_to(int(ids.size())));
                ids = ids+text(seed*1000+start*100+step,1+up_to(30));
                Chats::Chat * c;
                const int n = s.ask(ids,"",&c);
                ++asked;
                if (n < 0) continue;
                kept += n > 0;
                const auto answer = text(step,1+up_to(20));
                if (s.chip.send(s.store,*c,answer) == READY) s.store.accept(*c,answer.data(),up_to(int(answer.size())+1));
                talks.push_back(c->ids);
                s.store.rest(*c);
                s.check();
                s.done(99);
                int after = up_to(60);
                std::vector<Chats::Chat *> all;
                for (auto & x : s.store.list) if (!x.running) all.push_back(&x);
                for (auto * x : all) { int parts; if (!s.files.write(*x,after,parts)) { ++stopped; break; } after -= parts; }
                uint64_t sum = 0;
                for (const auto & e : std::filesystem::directory_iterator(folder)) sum += e.file_size();
                MUST(sum <= 3 << 20);
            }
            loaded += s.loaded;
        }
        if (record) end_trace(v[3]);
    }
    std::printf("%zu %zu %zu %zu %zu",asked,kept,loaded,stopped,starts);
}""", limit, recording(f"files-{limit}", tmp_path))
    same_recording(f"files-{limit}", tmp_path)
    asked, kept, loaded, stopped, starts = map(int, out)
    print(f"{asked} questions after {starts} starts, {kept} went on, {loaded} of them from a file, writing was interrupted {stopped} times")
    assert loaded > 100 and stopped > 100 and kept > asked / 3


def test_recordings_with_files_can_be_replayed(tmp_path):
    kept = sorted(KEPT.glob("files-*.txt"))
    assert len(kept) == 2
    out = run(tmp_path, FILES + REPLAY + """
struct Replayed : Shop {
    using Shop::Shop;
    template <class C, class I> void other(const std::string & what, std::istringstream & s, C chat, I ids) {
        std::string x;
        int a, b;
        if (what == "find") { s >> x >> a; const std::string salt = x == "-" ? "" : x; files.find(ids(),salt,a,b); }
        else if (what == "load") {
            s >> a >> b;
            auto i = std::find_if(files.list.begin(),files.list.end(),[&](auto & f) { return files.name(f.name) == str(a); });
            MUST(i != files.list.end());
            files.load(i,b);
        }
        else if (what == "write") { auto & c = chat(); s >> a; files.write(c,a,b); }
        else if (what == "forget") files.clear();
        else { std::printf("unknown action %s\\n",what.c_str()); std::exit(1); }
    }
};
int main(int n, char ** v) {
    for (int i = 2; i < n; ++i) {
        ToldFiles::names.clear();
        // The line is written by Shop itself
        replay<Replayed>(v[i],[&](std::istringstream & s) { size_t limit; uint64_t most; std::string model; s >> limit >> most >> model; trace.text.erase(trace.text.rfind("engine")); return std::make_unique<Replayed>(std::string(v[1])+std::to_string(i),limit,most,model.c_str()); });
    }
}""", tmp_path / "chats", *kept)
    assert min(map(int, out)) > 150


def test_the_bytes_of_a_file_are_those_of_the_example(tmp_path):
    """A version in another language has to write and read exactly this. 20 tokens of the made-up model, then 5 more."""
    out = files(tmp_path, """
int main(int, char ** v) {
    Chats::Chat * c;
    Shop s(v[1],1 << 20,1 << 30,"example");
    MUST(s.ask({5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24},"me",&c) == 0); c->learned = {0.5f,-2}; s.store.rest(*c); MUST(s.save());
    MUST(s.ask({5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,1,2,3,4,5},"me",&c) == 20); s.store.rest(*c); MUST(s.save());
    std::printf("%s",(s.files.folder/s.files.list.front().name).c_str());
}""")
    data = open(out[0], "rb").read()
    example = KEPT / "example.mpchat.gz"
    if WRITE:
        example.write_bytes(gzip.compress(data, 9, mtime=0))
    assert data == gzip.decompress(example.read_bytes())
    other = tmp_path / "other"
    other.mkdir()
    (other / "a.mpchat").write_bytes(data)
    run(tmp_path, FILES + """
int main(int, char ** v) {
    Chats::Chat * c;
    Shop s(v[1],1 << 20,1 << 30,"example");
    MUST(s.ask({5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,1,2,3,4,5,6},"me",&c) == 25 && s.loaded == 1 && c->learned == std::vector<float>({0.5f,-2}));
    s.chip.finish(9); s.check();
}""", other)
