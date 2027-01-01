// See row_store.h. Needs nothing but the system.
#include "row_store.h"

#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace {
constexpr size_t BLOCK = 4096;          // what one read takes from the file
constexpr size_t PIECE = 512;           // most rows of one job. Whoever waits for a row waits for its job at most
constexpr uint8_t COMING = 1, READY = 2, FAILED = 3;

struct Item { uint32_t row, at; };
struct Job {
    std::vector<Item> items;
    std::atomic<size_t> next{0}, left{0};
};

// Memory that is zero and taken from the system only where it is used.
template<class T> struct Zeros {
    T * p = nullptr; size_t bytes = 0;
    bool get(size_t n) {
        bytes = n*sizeof(T);
        void * q = mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
        if (q == MAP_FAILED) return false;
        p = static_cast<T *>(q);
        return true;
    }
    ~Zeros() { if (p) munmap(p,bytes); }
    T & operator[](size_t i) const { return p[i]; }
};
static_assert(sizeof(std::atomic<uint8_t>) == 1 && std::atomic<uint8_t>::is_always_lock_free,"a zero byte has to be a valid state");
}

struct mp_rows {
    int file = -1;
    uint64_t offset = 0, rows = 0;
    size_t bytes = 0, room = 0, most = 0, hand = 0;
    Zeros<char> data;
    Zeros<uint32_t> key, next, head, pins;      // key: row + 1. next, head: place + 1, chains of places with the same hash. 0: none
    Zeros<std::atomic<uint8_t>> state;
    Zeros<uint8_t> used;                        // asked for again since the hand came by
    std::mutex lock;
    std::condition_variable work, arrived;
    std::deque<std::shared_ptr<Job>> line;
    std::vector<std::thread> team;
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> failed{0};
    mp_rows_stats stats{};

    ~mp_rows() {
        { std::lock_guard<std::mutex> g(lock); stop = true; }
        work.notify_all();
        for (auto & t : team) t.join();
        if (file >= 0) ::close(file);
    }

    // ---- the index, only with the lock
    uint32_t & chain(uint32_t row) const { return head[size_t((uint64_t(row)*11400714819323198485ull) >> 32)%room]; }
    size_t find(uint32_t row) const {           // place + 1
        size_t at = chain(row);
        while (at && key[at-1] != row+1) at = next[at-1];
        return at;
    }
    void forget(size_t at) {
        uint32_t * p = &chain(key[at]-1);
        while (*p != at+1) p = &next[*p-1];
        *p = next[at];
        key[at] = 0;
    }
    size_t take(uint32_t row) {                 // place + 1, 0: everything is in use
        for (size_t n = 0; n < 2*room; ++n) {
            const size_t at = hand;
            hand = hand+1 == room ? 0 : hand+1;
            if (pins[at] || state[at].load(std::memory_order_acquire) == COMING) continue;
            if (used[at]) { used[at] = 0; continue; }
            if (key[at]) forget(at);
            uint32_t & first = chain(row);
            key[at] = row+1; next[at] = first; first = uint32_t(at+1);
            state[at].store(COMING,std::memory_order_relaxed);
            return at+1;
        }
        return 0;
    }

    // ---- reading
    bool read(char * to, uint32_t row) {
        alignas(BLOCK) thread_local char part[2*BLOCK];
        const uint64_t at = offset+uint64_t(row)*bytes, from = at/BLOCK*BLOCK;
        const size_t want = size_t(at-from)+bytes, size = want > BLOCK ? 2*BLOCK : BLOCK;
        ssize_t got;
        do got = pread(file,part,size,off_t(from)); while (got < 0 && errno == EINTR);      // less than size at the file's end
        if (got < ssize_t(want)) { ++failed; return false; }
        std::memcpy(to,part+(at-from),bytes);
        return true;
    }
    void fill(Job & job, size_t i) {
        const Item x = job.items[i];
        state[x.at].store(read(data.p+size_t(x.at)*bytes,x.row) ? READY : FAILED,std::memory_order_release);
        if (job.left.fetch_sub(1) == 1) { { std::lock_guard<std::mutex> g(lock); } arrived.notify_all(); }
    }
    void leave(const std::shared_ptr<Job> & job) {          // with the lock: nothing of it is left to take
        const auto it = std::find(line.begin(),line.end(),job);
        if (it != line.end()) line.erase(it);
    }
    void run() {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED,0);
        std::unique_lock<std::mutex> g(lock);
        for (;;) {
            work.wait(g,[&] { return stop || !line.empty(); });
            if (stop) return;
            const auto job = line.front();
            g.unlock();
            bool more = true;
            for (size_t i; !stop && (i = job->next.fetch_add(1)) < job->items.size();) {
                if (more) { more = false; if (i+1 < job->items.size()) work.notify_one(); }        // one wakes the next, so the caller goes on at once
                fill(*job,i);
            }
            g.lock();
            leave(job);
            if (!line.empty()) work.notify_one();
        }
    }
    void send(std::vector<Item> & items, bool first) {      // with the lock
        if (items.empty()) return;
        auto job = std::make_shared<Job>();
        job->items.swap(items);
        job->left = job->items.size();
        first ? line.push_front(std::move(job)) : line.push_back(std::move(job));
        work.notify_one();
    }

    void ahead(const int32_t * wanted, size_t count) {
        std::vector<Item> items;
        for (size_t from = 0; from < count; from += PIECE) {
            const size_t end = std::min(count,from+PIECE);
            std::lock_guard<std::mutex> g(lock);
            bool full = false;
            for (size_t i = from; i < end && !full; ++i) {
                if (wanted[i] < 0 || uint64_t(wanted[i]) >= rows) continue;
                const uint32_t row = uint32_t(wanted[i]);
                ++stats.ahead;
                if (const size_t at = find(row)) { if (state[at-1].load(std::memory_order_acquire) != FAILED) used[at-1] = 1; continue; }
                const size_t at = take(row);
                if (!at) { full = true; break; }
                ++stats.ahead_missing;
                items.push_back({row,uint32_t(at-1)});
            }
            send(items,false);
            if (full) return;
        }
    }

    bool part(const int32_t * wanted, size_t count, char * out) {
        constexpr size_t NONE = SIZE_MAX;
        std::vector<size_t> places(count);
        std::vector<Item> items;
        std::unique_lock<std::mutex> g(lock);
        for (size_t i = 0; i < count; ++i) {
            const uint32_t row = uint32_t(wanted[i]);
            size_t at = find(row);
            if (at && state[at-1].load(std::memory_order_acquire) == FAILED && !pins[at-1]) { forget(at-1); state[at-1].store(0); at = 0; }      // try again
            if (at) used[at-1] = 1;
            else {
                ++stats.missing;
                at = take(row);
                if (at) items.push_back({row,uint32_t(at-1)});
            }
            if (at) ++pins[at-1];
            places[i] = at ? at-1 : NONE;
        }
        stats.asked += count;
        send(items,true);
        bool good = true;
        for (size_t i = 0; i < count; ++i) {
            const size_t at = places[i];
            while (at != NONE && state[at].load(std::memory_order_acquire) == COMING) {
                // This thread reads along. It sleeps only when every row has been taken by somebody.
                std::shared_ptr<Job> job;
                size_t k = 0;
                while (!line.empty()) {
                    const auto first = line.front();
                    k = first->next.fetch_add(1);
                    if (k < first->items.size()) { job = first; break; }
                    line.pop_front();
                }
                if (job) { g.unlock(); fill(*job,k); g.lock(); }
                else arrived.wait(g,[&] { return state[at].load(std::memory_order_acquire) != COMING; });
            }
        }
        g.unlock();
        for (size_t i = 0; i < count; ++i) {
            const size_t at = places[i];
            char * to = out+i*bytes;
            if (at != NONE && state[at].load(std::memory_order_acquire) == READY) std::memcpy(to,data.p+at*bytes,bytes);
            else good = read(to,uint32_t(wanted[i])) && good;       // no place was free, or the first try failed
        }
        g.lock();
        for (const size_t at : places) if (at != NONE) --pins[at];
        return good;
    }
};

extern "C" mp_rows * mp_rows_open(const char * path, uint64_t offset, uint32_t row_bytes, uint64_t rows, uint64_t memory_bytes, int readers, char * error, size_t error_bytes) {
    const auto fail = [&](const char * why) -> mp_rows * { if (error && error_bytes) snprintf(error,error_bytes,"%s",why); return nullptr; };
    try {
        constexpr size_t INDEX = 4*sizeof(uint32_t)+2;
        if (!path || !row_bytes || row_bytes > BLOCK || !rows || rows > uint64_t(INT32_MAX)+1 || readers < 1 || readers > 256) return fail("unusable table or number of readers");
        const uint64_t room = std::min<uint64_t>(memory_bytes/(row_bytes+INDEX),UINT32_MAX-1);
        if (room < 1024) return fail("too little memory");
        auto s = std::make_unique<mp_rows>();
        s->file = open(path,O_RDONLY|O_CLOEXEC);
        struct stat info;
        if (s->file < 0 || fstat(s->file,&info)) return fail(strerror(errno));
        if (!S_ISREG(info.st_mode) || offset > uint64_t(info.st_size) || (uint64_t(info.st_size)-offset)/row_bytes < rows) return fail("the file is shorter than the table");
        fcntl(s->file,F_NOCACHE,1);
        fcntl(s->file,F_RDAHEAD,0);
        s->offset = offset; s->rows = rows; s->bytes = row_bytes; s->room = size_t(room); s->most = std::min<size_t>(4096,s->room/4);
        if (!s->data.get(s->room*s->bytes) || !s->key.get(s->room) || !s->next.get(s->room) || !s->head.get(s->room) || !s->pins.get(s->room) || !s->state.get(s->room) || !s->used.get(s->room)) return fail("no memory");
        s->team.reserve(size_t(readers));
        for (int i = 0; i < readers; ++i) s->team.emplace_back([p = s.get()] { p->run(); });
        return s.release();
    } catch (const std::exception & e) { return fail(e.what()); }
}

extern "C" void mp_rows_close(mp_rows * s) { delete s; }

extern "C" void mp_rows_ahead(mp_rows * s, const int32_t * wanted, size_t count) {
    try { s->ahead(wanted,count); } catch (const std::exception &) {}        // no memory for a list: get reads these rows itself
}

extern "C" int mp_rows_get(mp_rows * s, const int32_t * wanted, size_t count, void * out) {
    const auto began = std::chrono::steady_clock::now();
    for (size_t i = 0; i < count; ++i) if (wanted[i] < 0 || uint64_t(wanted[i]) >= s->rows) return -1;
    bool good = true;
    try { for (size_t i = 0; i < count && good; i += s->most) good = s->part(wanted+i,std::min(count-i,s->most),static_cast<char *>(out)+i*s->bytes); }
    catch (const std::exception &) { good = false; }
    const double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-began).count();
    std::lock_guard<std::mutex> g(s->lock);
    s->stats.waited_ms += ms;
    return good ? 0 : -1;
}

extern "C" void mp_rows_read_stats(mp_rows * s, mp_rows_stats * stats) {
    std::lock_guard<std::mutex> g(s->lock);
    *stats = s->stats;
    stats->failed = s->failed;
}
