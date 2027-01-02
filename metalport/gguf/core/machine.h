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
        [this](Piece p, size_t) { const mp_piece q{p.at,p.place}; mp_give(engine.at,&q); }) {
        store.mark = info.saved;
        store.unneeded = [this] { return give_up_copies(); };
        store.busy = [this] { return !flights.empty(); };
        store.reaches = [this](const Chats::Point & p, int n) { return waiting.count(p.state.get()) ? n == p.at : mp_back(engine.at,p.state->piece.place,n) != 0; };
    }

    ~Machine() { moves.clear(); for (const auto & s : states) give(s.second); for (const auto & p : idle) give(p); }

    // Models that mix all tokens in a state of fixed size: each running chat has one, and it can't be cut to fewer tokens. So a chat goes on only from the
    // places of which the store has a copy.
    bool continues() const { return !info.state || info.saved; }
    bool files() const { return !info.state; }          // chat_files.h doesn't write copies yet
    size_t state_bytes() const { return (states.size()+idle.size())*info.state; }
    // Before a chat rests or is closed, when nothing of it is under way. If nobody else runs, its state stays ready for the next chat, because new memory is slow at its first use.
    void leave(const Chat & c) {
        const auto i = states.find(&c);
        if (i == states.end()) return;
        // It may leave before its first piece: then no copy has to come into this state any more.
        moves.erase(std::remove_if(moves.begin(),moves.end(),[&](const Move & m) { return m.copy.to == i->second.place; }),moves.end());
        idle.push_back(i->second);
        states.erase(i);
        trim();
    }
    void set_aside() { if (info.state) store.lay_aside((std::max<size_t>(1,states.size()+idle.size())-1)*info.state); }
    // The chat may go on from its present end later. Nothing of it is under way. A copy of its state is made with the next piece or round of anybody, before that
    // one begins, so it needs no work of its own on the chip.
    void point(Chat & c, bool fork = false) {
        if (!info.state) { store.point(c,fork); return; }
        const auto i = states.find(&c);
        // A state that is still to come from a copy has the tokens of some other chat.
        if (i == states.end() || std::any_of(moves.begin(),moves.end(),[&](const Move & m) { return m.copy.to == i->second.place; }) || !mp_back(engine.at,i->second.place,c.length())) return;
        if (const auto to = store.point(c,fork)) { moves.push_back({{i->second.place,to->piece.place},to}); waiting[to.get()] = i->second.place; }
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
        const bool begins = info.state && !states.count(&c);
        if (begins) {
            if (!seat(c)) return Room::later;
            // The first running chat's state is there in any case. Every other one counts towards the limit for chats, so who rests makes way, and if that isn't enough this one waits
            if (!store.lay_aside((states.size()+std::max<size_t>(1,idle.size())-1)*info.state)) return Room::later;
            mp_piece fresh{};
            if (idle.empty() && mp_take(engine.at,info.state,&fresh) != MP_OK) return states.empty() ? Room::never : Room::later;
            if (idle.empty()) idle.push_back(fresh);
            if (c.length() && !c.start) throw std::runtime_error("a chat without a copy of its state");
        }
        const auto before = sent.find(&c);
        const Room room = store.room(c,before == sent.end() ? 0 : before->second,rows,copies);
        // It gets its state last. Its piece is sent right behind this, so nobody can ask for the state that it overwrites in between.
        if (begins && room == Room::ready) {
            uint64_t from = 0;
            if (c.length()) {
                const auto w = waiting.find(c.start.get());
                from = w == waiting.end() ? c.start->piece.place : w->second;       // that copy is still to be made, so this one comes from the same state
            }
            // Best the very state that the copy would come from, then one that no copy waits for.
            const auto rank = [&](const mp_piece & p) { return p.place == from ? 2 : int(!source(p.place)); };
            const auto i = std::max_element(idle.begin(),idle.end(),[&](const auto & a, const auto & b) { return rank(a) < rank(b); });
            const mp_piece mine = *i;
            idle.erase(i);
            if (from && from != mine.place) moves.push_back({{from,mine.place},from == c.start->piece.place ? c.start : nullptr});
            c.start = nullptr;
            states[&c] = mine;
        }
        if (begins && room != Room::ready) set_aside();
        return room;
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
        trim();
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
    bool copies_wait() const { return !moves.empty(); }         // what comes next has to wait until nothing is under way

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
    struct Move { mp_copy copy; Chats::Held held; };     // held: the block of the store that it reads or writes, if any
    std::vector<Move> moves;                            // copies of states, for the next piece or round
    std::map<const Chats::Block *, uint64_t> waiting;   // copies among them that the store has already, and the state they come from
    bool source(uint64_t state) const { return std::any_of(moves.begin(),moves.end(),[&](const Move & m) { return m.copy.from == state; }); }
    // A copy is only a convenience: one that no chat has any more is not made, and its room is free at once.
    bool give_up_copies() {
        const auto unwanted = [&](const Move & m) {
            return m.held && m.copy.to == m.held->piece.place && !m.held->users && std::none_of(store.list.begin(),store.list.end(),[&](const Chat & c) { return c.start == m.held; }); };
        for (const auto & m : moves) if (unwanted(m)) waiting.erase(m.held.get());
        const auto end = std::remove_if(moves.begin(),moves.end(),unwanted);
        const bool some = end != moves.end();
        moves.erase(end,moves.end());
        return some;
    }
    void trim() {
        for (size_t i = 0; flights.empty() && idle.size() > size_t(states.empty()) && i < idle.size();) if (source(idle[i].place)) ++i; else { give(idle[i]); idle.erase(idle.begin()+i); }
        set_aside();
    }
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
        if (!moves.empty() && !flights.empty()) throw std::runtime_error("a copy of a state while something is under way");
        give_up_copies();
        for (auto & m : moves) { all.push_back(m.copy); if (m.held) f.lease.push_back(std::move(m.held)); }
        moves.clear();
        waiting.clear();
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
