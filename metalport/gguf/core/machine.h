// The store of chats (chats.h) on top of the engine (engine_c.h), and nothing else of the engine. The worker uses only this: the store, and
// read, round and wait. Work is handed over and comes back in the same order, and counts only when the worker accepts it.
#pragma once
#include "chats.h"
#include "engine_c.h"
#include <deque>
#include <map>
#include <stdexcept>

namespace around {

using Chat = Chats::Chat;
using Room = Chats::Room;

// One chat's part of a piece or round that has come back.
struct Done {
    Chat * chat = nullptr;
    std::vector<int> tokens;        // new tokens of the answer. The last one is not in memory, the next round begins with it
    int rows = 0;                   // rows that were checked, 0 for a piece without guesses
    int over = 0;                   // the engine knows that the answer has ended here
    double ms = 0;
    bool stopped = false;           // the piece ended early and the chat is as before
};

// kernels and models are folders. Without models the GPU reads long prompts alone, without a draft nobody guesses.
struct Files { std::string kernels, model, draft, models; };

struct Engine {
    mp_engine * at;
    mp_info info{};
    Engine(const Files & f, int context) {
        const auto or_none = [](const std::string & s) { return s.empty() ? nullptr : s.c_str(); };
        char why[512] = "the engine did not start";
        at = mp_open(f.kernels.c_str(),f.model.c_str(),or_none(f.draft),or_none(f.models),context,why,sizeof why);
        if (!at) throw std::runtime_error(why);
        mp_about(at,&info);
    }
    Engine(const Engine &) = delete;
    ~Engine() { mp_close(at); }
    void need(int result) const { if (result != MP_OK) throw std::runtime_error(mp_error(at)); }
};

struct Machine {
    Engine engine;
    const mp_info & info = engine.info;
    std::string left_out() const { return mp_notes(engine.at); }        // kernel files that don't compile on this Mac
    Chats store;
    struct Next {
        Chat * chat;
        const mp_choice * choice;
        int token = 0;                      // the newest one of its answer
        int left = 1;                       // how many more the answer may get
    };

    Machine(const Files & files, int context) : engine(files,context), store(kinds(engine.info),engine.info.block,size_t(1) << 30,
        [this](size_t bytes) { mp_piece p{}; if (mp_take(engine.at,bytes,&p) != MP_OK) p = {}; return Piece{p.at,p.place,nullptr}; },
        [this](Piece p, size_t) { const mp_piece q{p.at,p.place}; mp_give(engine.at,&q); }) {}

    ~Machine() { for (const auto & s : states) give(s.second); for (const auto & p : idle) give(p); }

    // Models that mix all tokens in a state of fixed size: each running chat has one, and it can't be cut to fewer tokens. Until copies of it are
    // kept (chats.h), no chat of such a model is continued or begins with the rows of another one.
    bool continues() const { return !info.state; }
    size_t state_bytes() const { return (states.size()+idle.size())*info.state; }
    // Before a chat rests or is closed, when nothing of it is under way. One state stays ready for the next chat, because new memory is slow at its first use.
    void leave(const Chat & c) {
        const auto i = states.find(&c);
        if (i == states.end()) return;
        if (idle.empty()) idle.push_back(i->second); else give(i->second);
        states.erase(i);
    }
    // These tokens will be read soon. The engine may fetch what it needs for them from the disk. Changes only the time.
    void soon(const std::vector<int32_t> & ids, int known) { engine.need(mp_soon(engine.at,ids.data(),known,int(ids.size()))); }

    // Whether this chat has a state or may take one. Not more chats than share a round have one, and together they take at most STATES. The others wait
    // until one of those ends. A single one always works.
    static constexpr uint64_t STATES = uint64_t(1) << 30;
    int seats() const { return std::min<int>(info.together,int(std::max<uint64_t>(1,STATES/info.state))); }
    bool seat(const Chat & c) const { return !info.state || states.count(&c) || int(states.size()) < seats(); }

    // Before each piece and round: room for these rows behind all that is under way.
    Room room(Chat & c, int rows) {
        if (info.state && !states.count(&c)) {
            if (!seat(c)) return Room::later;
            mp_piece fresh{};
            if (idle.empty() && mp_take(engine.at,info.state,&fresh) != MP_OK) return states.empty() ? Room::never : Room::later;
            if (idle.empty()) idle.push_back(fresh);
            states[&c] = idle.back();
            idle.pop_back();
        }
        const auto i = sent.find(&c);
        return store.room(c,i == sent.end() ? 0 : i->second,rows,copies);
    }
    // more: tokens of the same prompt that come later. last: with the first token of the answer. guesses: so many of the last tokens are a likely
    // beginning of the answer. What comes back then has those that were right, and the token behind them.
    void read(Chat & c, const int * tokens, int count, int more, bool last, int guesses, const mp_choice & choice, int left) {
        Flight f({{&c,count}});
        const auto parts = tables(f,{{&c,&choice,0,left}});
        const auto copy = take_copies(f);
        engine.need(mp_read(engine.at,parts.data(),tokens,count,more,last,guesses,copy.data(),int(copy.size())));
        send(std::move(f));
    }
    // The same chats as in the round that is under way, if there is one.
    void round(const std::vector<Next> & all) {
        Flight f;
        for (const auto & n : all) f.rows.push_back({n.chat,info.rows});
        const auto parts = tables(f,all);
        const auto copy = take_copies(f);
        engine.need(mp_round(engine.at,parts.data(),int(parts.size()),copy.data(),int(copy.size())));
        send(std::move(f));
    }
    std::vector<Done> wait(const std::function<bool()> & stop) {
        mp_result r{};
        engine.need(mp_wait(engine.at,[](void * ask) { return int32_t((*static_cast<const std::function<bool()> *>(ask))()); },const_cast<std::function<bool()> *>(&stop),&r));
        const Flight f = std::move(flights.front());    // its blocks go back at the end
        flights.pop_front();
        std::vector<Done> all;
        for (size_t i = 0; i < f.rows.size(); ++i) {
            const auto & [chat,rows] = f.rows[i];
            if (!(sent[chat] -= rows)) sent.erase(chat);
            const mp_gain & g = r.part[i];
            all.push_back({chat,{g.tokens,g.tokens+g.count},g.rows,g.over,r.ms,r.stopped != 0});
            if (g.over == MP_FAULT) throw std::runtime_error("a score was no number");
        }
        return all;
    }
    // How many of these tokens, guesses included, the next piece should take.
    int cut(const Chat & c, int left, int guesses = 0) const { return mp_cut(engine.at,c.length(),left,guesses); }
    size_t under_way() const { return flights.size(); }

private:
    struct Flight {
        std::vector<std::pair<Chat *, int>> rows;
        Chats::Lease lease;
        std::vector<std::vector<uint64_t>> tables;
        Flight(std::vector<std::pair<Chat *, int>> r = {}) : rows(std::move(r)) {}
    };
    std::vector<Chats::Copy> copies;                    // for the next piece or round
    std::map<const Chat *, int> sent;                   // rows under way, at most
    std::deque<Flight> flights;
    std::map<const Chat *, mp_piece> states;            // of running chats
    std::vector<mp_piece> idle;
    void give(const mp_piece & p) { mp_give(engine.at,&p); }

    static std::vector<Kind> kinds(const mp_info & i) { std::vector<Kind> k; for (int n = 0; n < i.kinds; ++n) k.push_back({size_t(i.bytes[n]),i.window[n]}); return k; }
    std::vector<mp_part> tables(Flight & f, const std::vector<Next> & all) {
        std::vector<mp_part> parts;
        for (const auto & n : all) {
            mp_part p{};
            p.chat = n.chat->used;          // a number for each open(), the same until rest()
            p.stored = n.chat->length();
            p.entries = (p.stored+rows_of(f,n.chat)+store.tokens-1)/store.tokens;
            p.choice = *n.choice;
            p.text = n.chat->ids.data();
            p.token = n.token;
            p.left = n.left;
            if (info.state) p.state = states.at(n.chat).place;
            for (int k = 0; k < info.kinds; ++k) {
                f.tables.emplace_back(p.entries);
                store.table(*n.chat,k,f.tables.back().data(),p.entries);
                p.table[k] = f.tables.back().data();
            }
            parts.push_back(p);
            for (auto & b : store.lend(*n.chat)) f.lease.push_back(b);
        }
        return parts;
    }
    int rows_of(const Flight & f, const Chat * c) const {
        const auto i = sent.find(c);
        int n = i == sent.end() ? 0 : i->second;
        for (const auto & r : f.rows) if (r.first == c) n += r.second;
        return n;
    }
    std::vector<mp_copy> take_copies(Flight & f) {
        std::vector<mp_copy> all;
        for (const auto & c : copies) {
            all.push_back({c.from->piece.place,c.to->piece.place});
            f.lease.push_back(c.from);
            f.lease.push_back(c.to);
        }
        copies.clear();
        return all;
    }
    void send(Flight f) { for (const auto & [chat,rows] : f.rows) sent[chat] += rows; flights.push_back(std::move(f)); }
};

}  // namespace around
