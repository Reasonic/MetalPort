// Kept chats in files, so that they outlive the engine and more of them fit. Only in a folder that the user names: the text of the chats is
// then on the disk, and the files are not encrypted.
//
// A file, version 2. Numbers are little endian, u32/u64 without a sign, i32 with, f32 IEEE. Everything large begins on a page of 16,384 bytes.
//   at 0 and 4,096   two heads of 56 bytes: 8 bytes "MPchat", 0, 0; u32 version; u32 0; u64 number, u64 place and u64 bytes of the index,
//                    u64 hash of the index, u64 hash of the head's first 48 bytes. The valid head with the higher number counts, and
//                    version `number` has its head at number % 2 * 4,096.
//   index            lists, each a u64 count and its values: bytes of what it was made with (shape()), bytes of the salt, i32 tokens of the
//                    text, i32 points (place, 1 for a fork or 0), f32 learned, then for each kind: u64 places of its blocks (0: not there)
//                    and i32 numbers of valid rows in them
//   blocks           as they are in memory. Hashes are FNV-1a with 64 bits
// A new version writes only what changed, into space that the valid one doesn't use, then its index, then the other head. So a chat that
// grows adds its new blocks, and a file is whole at every moment, also if the engine is killed while it writes.
//
// Two engines may use one folder. A file is locked while it is read or written, and who finds it changed by the other leaves it alone.
#pragma once
#include "chats.h"
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

namespace around {

struct ChatFiles {
    static uint64_t hash(const void * from, size_t n) { uint64_t h = 1469598103934665603ull; for (auto * p = static_cast<const uint8_t *>(from); n--; ++p) h = (h^*p)*1099511628211ull; return h; }
    static constexpr const char * END = ".mpchat";
    static constexpr char MAGIC[8] = {'M','P','c','h','a','t',0,0};
    static constexpr uint32_t VERSION = 2;              // 1 was the format for llama.cpp's states
    static constexpr uint64_t PAGE = 16384;
    static constexpr size_t PART = size_t(4) << 20;     // between two parts a question may come first
    struct Head { char magic[8]; uint32_t version, zero; uint64_t number, at, bytes, index, self; };
    static_assert(sizeof(Head) == 56 && offsetof(Head,self) == 48 && sizeof(float) == 4 && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
    struct File {
        std::string name;
        uint64_t number = 0, bytes = 0, index_at = 0, index_bytes = 0;      // number 0: of another model or build, or broken. It only counts for the limit
        Chats::Ids ids;
        std::string salt;
        std::vector<Chats::Point> points;
        std::vector<float> learned;
        std::vector<std::vector<uint64_t>> at;      // [kind][i]: the block's place in the file, 0: not there
        std::vector<std::vector<int32_t>> rows;         // how many of its rows were valid
    };

    Chats & store;
    std::filesystem::path folder;       // empty: off
    uint64_t most = 0;
    std::string model;                  // what a file must have been made with: model, build, and the order inside a block
    std::list<File> list;               // newest first

    explicit ChatFiles(Chats & s) : store(s) {}

    void use(const std::string & path, uint64_t limit, const std::string & made) {
        list.clear();
        folder = path; most = limit; model = made;
        if (folder.empty()) return;
        // A new folder is only for this user. One that was there keeps its rights, others may use it too. The files are always 0600.
        if (folder.has_parent_path()) std::filesystem::create_directories(folder.parent_path());
        if (mkdir(folder.c_str(),0700) && !std::filesystem::is_directory(folder)) throw std::runtime_error("cannot use the folder for chats");
        std::vector<std::pair<std::filesystem::file_time_type,std::string>> names;
        for (const auto & e : std::filesystem::directory_iterator(folder)) {
            std::error_code ignored;
            if (!mine(e.path())) continue;
            if (e.path().extension() == END) names.emplace_back(e.last_write_time(ignored),e.path().filename());
            else if (e.path().extension() == ".part" && e.path().stem().extension() == END) {        // from an engine that was stopped, unless another one writes it now
                Handle h(e.path(),O_RDWR);
                if (h.lock(LOCK_EX)) std::filesystem::remove(e.path(),ignored);
            }
        }
        std::sort(names.rbegin(),names.rend());
        for (const auto & n : names) {
            File f;
            Handle h(folder/n.second,O_RDONLY);
            if (!h.lock(LOCK_SH) || !look(h,f)) { f = {}; std::error_code e; f.bytes = std::filesystem::file_size(folder/n.second,e); if (e) f.bytes = 0; }
            f.name = n.second;
            list.push_back(std::move(f));
        }
        trim(0,"");
    }

    // The file that gives more than `least` tokens of a prompt, the most of all. kept: how many.
    std::list<File>::iterator find(const Chats::Ids & ids, const std::string & salt, int least, int & kept) {
        auto best = list.end();
        for (auto i = list.begin(); i != list.end(); ++i) {
            if (!i->number || i->salt != salt) continue;
            int same = 0;
            const int n = store.reach(i->ids,i->points,ids,[&](size_t k, int b) { return i->at[k][b] != 0; },same);
            if (n > least) { best = i; least = n; }
        }
        kept = best == list.end() ? 0 : least;
        return best;
    }

    // Brings back the first `kept` tokens as a chat that rests, so that open() goes on from it. Every block is read straight into its place.
    bool load(std::list<File>::iterator i, int kept) {
        Handle h(folder/i->name,O_RDONLY);
        File f;
        if (!h.lock(LOCK_SH)) { if (h.fd < 0) list.erase(i); return false; }
        if (!look(h,f) || f.number != i->number || f.index_at != i->index_at) {      // another engine was here
            if (!f.number) { f = {}; f.bytes = h.size(); }
            f.name = i->name; *i = std::move(f);
            return false;
        }
        const auto there = [&](size_t k, int b) { return f.at[k][b] != 0; };
        std::vector<Chats::Point> points;
        for (const auto & p : f.points) if (p.at <= kept && store.complete(p.at,there)) points.push_back(p);
        std::vector<std::vector<bool>> has(store.kinds.size());
        for (size_t k = 0; k < has.size(); ++k) for (int b = 0; b*store.tokens < kept; ++b)
            has[k].push_back(there(k,b) && (store.seen(k,b,kept) || std::any_of(points.begin(),points.end(),[&](const Chats::Point & p) { return store.seen(k,b,p.at); })));
        const bool whole = kept == int(f.ids.size());
        auto * c = store.admit({f.ids.begin(),f.ids.begin()+kept},f.salt,std::move(points),has);
        if (!c) return false;
        for (size_t k = 0; k < has.size(); ++k) for (size_t b = 0; b < has[k].size(); ++b)
            if (has[k][b] && !h.get(c->blocks[k][b]->piece.at,store.size(k),f.at[k][b])) { store.close(*c); drop(i); return false; }
        forget(i->name,false);                           // an older state of the same chat in memory gets a file of its own
        c->learned = f.learned;
        c->file = i->name;
        c->written = whole;
        store.rest(*c);
        utimes((folder/i->name).c_str(),nullptr);       // the oldest go first, and this one was just used
        list.splice(list.begin(),list,i);
        return true;
    }

    // Writes what changed in a chat that rests. False: stop() said that something more important came. The file is then as it was before.
    template <class F> bool write(Chats::Chat & c, F stop) {
        if (folder.empty() || c.written || c.fixed || !c.length()) return true;
        auto old = std::find_if(list.begin(),list.end(),[&](const File & f) { return f.number && f.name == c.file; });
        Handle h;
        if (old != list.end()) {
            h.open(folder/old->name,O_RDWR);
            File now;
            if (h.fd < 0) { list.erase(old); old = list.end(); }
            else if (!h.lock(LOCK_EX) || !look(h,now) || now.number != old->number || now.index_at != old->index_at) { h.close(); old = list.end(); }
        }
        const bool fresh = old == list.end();
        File f;
        if (fresh) {
            std::random_device dice;
            char name[40];
            std::snprintf(name,sizeof name,"%08x%08x%08x%s",dice(),dice(),dice(),END);
            f.name = name;
        } else f.name = old->name;
        f.number = fresh ? 1 : old->number+1;
        f.ids = c.ids; f.salt = c.salt; f.points = c.points; f.learned = c.learned;
        // What the valid version uses stays. A block is the same if its valid rows are, and those depend on nothing but the text.
        const int same = fresh ? 0 : int(std::mismatch(old->ids.begin(),old->ids.end(),c.ids.begin(),c.ids.end()).first-old->ids.begin());
        std::vector<std::pair<uint64_t,uint64_t>> used{{0,PAGE}};
        if (!fresh) {
            used.emplace_back(old->index_at,round(old->index_bytes));
            for (size_t k = 0; k < old->at.size(); ++k) for (uint64_t at : old->at[k]) if (at) used.emplace_back(at,round(store.size(k)));
        }
        std::sort(used.begin(),used.end());
        const auto space = [&](uint64_t bytes) {        // the first gap that is large enough
            uint64_t at = PAGE;
            auto i = used.begin();
            for (; i != used.end() && i->first < at+round(bytes); ++i) at = std::max(at,i->first+i->second);
            used.insert(i,{at,round(bytes)});
            return at;
        };
        struct Write { const void * from; size_t bytes; uint64_t at; };
        std::vector<Write> todo;
        for (size_t k = 0; k < store.kinds.size(); ++k) {
            f.at.emplace_back(); f.rows.emplace_back();
            for (int b = 0; b < int(c.blocks[k].size()); ++b) {
                const int rows = std::min(store.tokens,c.length()-b*store.tokens);
                uint64_t at = 0;
                if (c.blocks[k][b]) {
                    if (!fresh && b < int(old->at[k].size()) && old->at[k][b] && old->rows[k][b] >= rows && b*store.tokens+rows <= same) at = old->at[k][b];
                    else todo.push_back({c.blocks[k][b]->piece.at,store.size(k),at = space(store.size(k))});
                }
                f.at[k].push_back(at); f.rows[k].push_back(at ? rows : 0);
            }
        }
        const auto index = pack(f);
        f.index_bytes = index.size();
        f.index_at = space(index.size());
        todo.push_back({index.data(),index.size(),f.index_at});
        uint64_t peak = 0;
        for (const auto & u : used) peak = std::max(peak,u.first+u.second);
        if (peak > most) { c.written = true; return true; }         // it never fits. An older version of it stays
        trim(peak,f.name);
        const auto path = folder/(fresh ? f.name+".part" : f.name);
        if (fresh) { h.open(path,O_RDWR|O_CREAT|O_EXCL|O_EXLOCK,0600); if (h.fd >= 0) fchmod(h.fd,0600); }
        bool good = h.fd >= 0, stopped = false;
        for (const auto & w : todo) for (size_t n = 0; good && n < w.bytes; n += PART) {
            stopped = stop();
            good = !stopped && h.put(static_cast<const char *>(w.from)+n,std::min(PART,w.bytes-n),w.at+n);
        }
        Head head{};
        std::memcpy(head.magic,MAGIC,sizeof MAGIC);
        head.version = VERSION; head.number = f.number; head.at = f.index_at; head.bytes = f.index_bytes; head.index = hash(index.data(),index.size()); head.self = hash(&head,offsetof(Head,self));
        good = good && h.size(std::max(peak,h.size())) && h.barrier() && h.put(&head,sizeof head,f.number%2*4096) && h.barrier();     // the blocks reach the disk before the head
        std::error_code failed;
        if (good && fresh) std::filesystem::rename(path,folder/f.name,failed);
        if (!good || failed) {
            if (fresh && h.fd >= 0) std::filesystem::remove(path,failed);
            if (!fresh) old->bytes = h.size();
            c.written = !stopped;       // a full disk, for example: not again before the next answer
            return !stopped;
        }
        uint64_t end = round(f.index_at+f.index_bytes);             // what only the version before needed, at the end of the file
        for (size_t k = 0; k < f.at.size(); ++k) for (uint64_t at : f.at[k]) if (at) end = std::max(end,at+round(store.size(k)));
        h.size(end);
        f.bytes = end;
        c.file = f.name;
        c.written = true;
        if (!fresh) list.erase(old);
        list.push_front(std::move(f));
        return true;
    }

    // All chats of every model in the folder. What memory still has is not written again, unless the chat goes on.
    void clear() {
        list.clear();
        for (auto & c : store.list) { c.file.clear(); c.written = true; }
        if (folder.empty()) return;
        std::error_code ignored;
        for (const auto & e : std::filesystem::directory_iterator(folder,ignored)) if (e.path().extension() == END && mine(e.path())) std::filesystem::remove(e.path(),ignored);
    }

private:
    struct Handle {
        int fd = -1;
        Handle() = default;
        Handle(const std::filesystem::path & p, int how) { open(p,how); }
        Handle(const Handle &) = delete;
        ~Handle() { close(); }
        void close() { if (fd >= 0) ::close(fd); fd = -1; }
        // Never through a link, and never a file of another user.
        void open(const std::filesystem::path & p, int how, int rights = 0) {
            close();
            fd = ::open(p.c_str(),how|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK,rights);
            struct stat s;
            if (fd >= 0 && (fstat(fd,&s) || !S_ISREG(s.st_mode) || s.st_uid != geteuid())) close();
            if (fd >= 0) fcntl(fd,F_NOCACHE,1);         // the system's cache would only take memory from the model
        }
        bool lock(int how) const { return fd >= 0 && !flock(fd,how|LOCK_NB); }
        bool get(void * to, uint64_t n, uint64_t at) const {
            for (auto * p = static_cast<char *>(to); n;) {
                const ssize_t r = pread(fd,p,std::min<uint64_t>(n,PART),off_t(at));
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) return false;
                p += r; n -= r; at += r;
            }
            return true;
        }
        bool put(const void * from, uint64_t n, uint64_t at) const {
            for (auto * p = static_cast<const char *>(from); n;) {
                const ssize_t w = pwrite(fd,p,n,off_t(at));
                if (w < 0 && errno == EINTR) continue;
                if (w <= 0) return false;
                p += w; n -= w; at += w;
            }
            return true;
        }
        uint64_t size() const { struct stat s; return fstat(fd,&s) ? 0 : uint64_t(s.st_size); }
        bool size(uint64_t n) const { return !ftruncate(fd,off_t(n)); }
        bool barrier() const { return fcntl(fd,F_BARRIERFSYNC) != -1 || !fsync(fd); }
    };

    static uint64_t round(uint64_t n) { return (n+PAGE-1)/PAGE*PAGE; }
    static bool mine(const std::filesystem::path & p) { struct stat s; return !lstat(p.c_str(),&s) && S_ISREG(s.st_mode) && s.st_uid == geteuid(); }

    std::string shape() const { std::string s = model+"\n"+std::to_string(store.tokens); for (const auto & k : store.kinds) s += " "+std::to_string(k.bytes)+":"+std::to_string(k.window); return s; }
    std::string pack(const File & f) const {
        std::string s;
        const auto all = [&](const auto & x) { const uint64_t n = x.size(); s.append(reinterpret_cast<const char *>(&n),8); s.append(reinterpret_cast<const char *>(x.data()),n*sizeof(x[0])); };
        std::vector<int32_t> points;
        for (const auto & p : f.points) { points.push_back(p.at); points.push_back(p.fork); }
        all(shape()); all(f.salt); all(f.ids); all(points); all(f.learned);
        for (size_t k = 0; k < f.at.size(); ++k) { all(f.at[k]); all(f.rows[k]); }
        return s;
    }

    // Reads heads and index. Nothing in a file is believed: it may be cut off, or somebody may have changed it.
    bool look(const Handle & h, File & f) const {
        const uint64_t end = h.size();
        Head head{};
        for (int i = 0; i < 2; ++i) {
            Head x;
            if (h.get(&x,sizeof x,i*4096) && !std::memcmp(x.magic,MAGIC,sizeof MAGIC) && x.version == VERSION && x.self == hash(&x,offsetof(Head,self)) && x.number > head.number) head = x;
        }
        if (!head.number || head.at < PAGE || head.at > end || head.bytes > end-head.at) return false;
        std::string s(head.bytes,0);
        if (!h.get(s.data(),s.size(),head.at) || hash(s.data(),s.size()) != head.index) return false;
        size_t at = 0;
        const auto all = [&](auto & x) {
            uint64_t n;
            if (s.size()-at < 8) return false;
            std::memcpy(&n,s.data()+at,8); at += 8;
            if (n > (s.size()-at)/sizeof(x[0])) return false;
            x.resize(n);
            if (n) std::memcpy(x.data(),s.data()+at,n*sizeof(x[0]));
            at += n*sizeof(x[0]);
            return true;
        };
        std::string made;
        std::vector<int32_t> points;
        if (!all(made) || made != shape() || !all(f.salt) || !all(f.ids) || !all(points) || points.size()%2 || !all(f.learned) || f.ids.empty() || f.ids.size() > size_t(1) << 30) return false;
        const size_t blocks = (f.ids.size()+store.tokens-1)/store.tokens;
        f.at.resize(store.kinds.size()); f.rows.resize(store.kinds.size());
        for (size_t k = 0; k < store.kinds.size(); ++k) {
            if (!all(f.at[k]) || !all(f.rows[k]) || f.at[k].size() != blocks || f.rows[k].size() != blocks) return false;
            for (uint64_t x : f.at[k]) if (x && (x < PAGE || x%PAGE || x > end || store.size(k) > end-x)) return false;
        }
        int last = 0;
        for (size_t i = 0; i < points.size(); i += 2) { if (points[i] <= last || points[i] > int(f.ids.size())) return false; f.points.push_back({last = points[i],points[i+1] != 0}); }
        if (!store.complete(int(f.ids.size()),[&](size_t k, int i) { return f.at[k][i] != 0; })) return false;
        f.number = head.number; f.bytes = end; f.index_at = head.at; f.index_bytes = head.bytes;
        return true;
    }
    // gone: on purpose, so the chat is not written again before it goes on. Otherwise old and new files would push each other out.
    void forget(const std::string & name, bool gone) { for (auto & c : store.list) if (c.file == name) { c.file.clear(); c.written = gone; } }
    void drop(std::list<File>::iterator i, bool gone = false) {
        forget(i->name,gone);
        std::error_code ignored;
        if (mine(folder/i->name)) std::filesystem::remove(folder/i->name,ignored);
        list.erase(i);
    }
    // Makes room for a file of this size, which takes the place of the one with its name. The oldest go.
    void trim(uint64_t bytes, const std::string & name) {
        for (;;) {
            uint64_t n = bytes;
            auto oldest = list.end();
            for (auto i = list.begin(); i != list.end(); ++i) if (i->name != name) { n += i->bytes; oldest = i; }
            if (n <= most || oldest == list.end()) return;
            drop(oldest,true);
        }
    }
};

// What kept rows depend on beside the build: each model's name, size, date and both ends (the first one describes it, the last one has weights.
// The date alone is not enough, two can be made in the same second), and the kernels, which say how a block is laid out.
inline std::string made_with(const std::vector<std::string> & models, const std::filesystem::path & kernels) {
    std::string made;
    const auto add = [&](const std::filesystem::path & p, bool whole) {
        const int fd = ::open(p.c_str(),O_RDONLY|O_CLOEXEC);
        struct stat s;
        if (fd >= 0 && !fstat(fd,&s) && S_ISREG(s.st_mode)) {
            std::string part(whole ? size_t(s.st_size) : std::min<size_t>(s.st_size,1 << 20),0);
            made += p.filename().string()+" "+std::to_string(s.st_size);
            if (!whole) made += " "+std::to_string(s.st_mtime);
            for (const off_t at : {off_t(0),off_t(s.st_size-part.size())}) {
                const ssize_t n = pread(fd,part.data(),part.size(),at);
                made += " "+std::to_string(ChatFiles::hash(part.data(),n < 0 ? 0 : size_t(n)));
                if (whole) break;
            }
            made += "; ";
        }
        if (fd >= 0) ::close(fd);
    };
    for (const auto & m : models) if (!m.empty()) add(m,false);
    std::vector<std::filesystem::path> all;
    std::error_code none;
    for (const auto & e : std::filesystem::recursive_directory_iterator(kernels,none)) all.push_back(e.path());
    std::sort(all.begin(),all.end());
    for (const auto & p : all) add(p,true);
    return made;
}

}  // namespace around
