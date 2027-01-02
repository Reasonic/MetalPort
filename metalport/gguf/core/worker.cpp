// The worker around our own engine. It reads the same lines as engine.cpp and writes the same ones, so the Python side takes either.
//
// It owns the chats' turns and the ends of their answers; the store (chats.h) their memory; the engine (machine.h) only reads pieces and runs rounds. Requests with a number run
// side by side: those that write share rounds if the engine can do that, a prompt is read in pieces in between, and a short new question goes
// first (turns.h). Requests without a number, and settings, wait until all others have ended.
#include "talk.h"
#include "machine.h"
#include "chat_files.h"
#include "turns.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <mach-o/dyld.h>
#include <map>
#include <sys/resource.h>

using around::Chat;
using around::Done;
using around::Machine;
using around::Room;

namespace {

constexpr int AHEAD = 2*MP_ROWS;         // room at the end of a full chat for guesses under way
constexpr int OPENING_MIN = 32;         // a shorter beginning is not worth a chat of its own
// A longer piece may be read by the GPU alone or by all units together, depending on whether those are loaded yet. All later answers go on from the
// beginning, so it is always read in the same way: otherwise they could differ from one start of the server to the next.
constexpr int OPENING_PIECE = 128;
const bool GUESS = !std::getenv("MP_MARKUP") || std::atoi(std::getenv("MP_MARKUP"));           // 0: an answer's silent beginning is never guessed
constexpr size_t CHATS_AUTO = size_t(1) << 30;
constexpr int FILE_MIN = 256;           // a file has to save at least so many tokens more than what is in memory
constexpr int AHEAD_REST = 100;         // ms without a line before the engine reads ahead
constexpr int AHEAD_MIN = 8;            // tokens of an answer that are worth it
constexpr size_t AHEAD_CHATS = 8;       // answers that wait to be read ahead, the newest
constexpr double END_MS = 2000;         // for what is not in a file yet when the engine ends

// What the next question of a chat will repeat.
struct Told {
    Json messages;              // with the answer
    std::string reasoning, salt;
    Ids input;                  // of the last question. Only while memory has its chat there is something to go on from
    int part;                   // tokens of a piece
};

struct Ask {
    Json id;
    Ids input, out;
    Answer answer;
    std::string salt, text, mode;
    int limit = 0;
    bool stream = false, eos = true, keeps = false;
    mp_choice choice{};
    StopTexts stops;
    std::string shown;          // with stop texts: the answer as far as it was let through
    int counted = 0;            // tokens up to the end of a stop text. Those behind it came in the same round and nobody sees them
    Json messages;              // only if its answer is to be read ahead
    std::string reasoning;
    int ahead_part = 0;         // tokens of a piece while reading ahead, 0: not wanted

    Chat * chat = nullptr;
    int fork = 0;               // others share the text up to here: a later chat may begin there
    int given = 0;              // tokens of input and out that were handed over
    int flying = 0;             // pieces and rounds of this chat that are under way
    uint64_t served = 0;        // when it was last chosen for the rounds of a slice
    bool stopped = false, left = false, done = false;
    bool told = false;          // the engine knows its tokens, settle()
    bool parked = false;        // it made room for the others and waits until one of them has ended
    Turn turn;

    Clock::time_point started = Clock::now(), first;
    int silent = 0;             // tokens of the answer before its first visible text
    int ahead = 0, filed = 0;   // tokens that were read ahead since the request before, and those that a file brought back
    double file_ms = 0;
    int held = 0, guessed = 0, rounds = 0, shared = 0, rows = 0, breaks = 0, rests = 0, again = 0, widths[MP_ROWS+1] = {};
    double prompt_ms = 0, first_ms = 0, decode_ms = 0, sent_ms = 0, seen_ms = 0;       // sent: when the engine got its first piece. seen: when its first visible text was ready

    int whole() const { return int(input.size()+out.size()); }
    bool writes() const { return chat && given == whole(); }
    Ids part(int from, int count) const {
        Ids ids;
        for (int i = from; i < from+count; ++i) ids.push_back(i < int(input.size()) ? input[i] : out[i-input.size()]);
        return ids;
    }
};

struct Worker {
    Words words;
    const int context;                          // tokens of a chat, as promised
    const std::vector<int> ends = words.enders(MP_ENDS);
    Machine machine;
    around::Chats & store;
    const mp_info & info;
    Input lines;
    std::list<std::unique_ptr<Ask>> asks;       // in the order in which they came, until their answer is out and nothing is under way
    std::list<std::string> later;               // lines that wait until all asks have ended
    Ids head, markup;                           // silent tokens of the last answer, and what they had in common with those before it
    std::list<std::vector<Ask *>> flights;      // whom each piece or round under way belongs to
    bool reading = false;                       // it is a piece
    Turn writers;                               // all that share rounds are one in the order of turns
    const Turn * last = nullptr;
    Clock::time_point slice = Clock::now(), chosen_at;
    double span = TurnRule::slice();            // ms, of this slice
    double read_ms = 0;                         // of what was read since the last round
    std::vector<Ask *> chosen;
    uint64_t served = 0;
    PieceSize pieces;
    Json standing;                              // how to read the template's own beginning
    Ids tried;
    around::ChatFiles files{store};             // off without a folder
    const around::Files made_of;
    int write_ms = 5000;                        // so long no line must come before chats are written to files
    std::list<Told> told;                       // newest first
    int ahead_n = 0;
    size_t wanted = 0;                          // another limit for all chats, 0: none. See settle()
    bool asked = false;                         // before the first request the beginning is read at once: that request would read it anyway
    uint64_t single = 0;                        // requests that go on from no chat

    Worker(const around::Files & f, int context):
        words(looked_at(f)), context(context), machine(f,context+AHEAD), store(machine.store), info(machine.info), made_of(f) {
        check(info.vocab == words.size(),"the engine and the words come from different models");
        markup = words.silent();
        markup.resize(std::min(markup.size(),size_t(MP_ROWS-1)));
        warm();
    }

    // Before anything is loaded, so that a damaged or unknown file is refused at once and with a reason
    static const char * looked_at(const around::Files & f) {
        char why[1024] = "";
        if (mp_look(f.model.c_str(),f.draft.empty() ? nullptr : f.draft.c_str(),why,sizeof why) != MP_OK) throw std::runtime_error(why);
        return f.model.c_str();
    }

    // The first state is used once before the first question, which would wait for new memory otherwise.
    void warm() {
        if (machine.continues()) return;
        Ids ids(8,0);
        try { Answer answer; int opening = 0; ids = words.tokenize({{"messages",Json::array({{{"role","user"},{"content","x"}}})}},answer,opening); } catch (const std::exception &) {}       // no template
        Chat & chat = *store.open(ids,std::string(1,0)).chat;
        const int count = std::min(machine.cut(chat,int(ids.size())),int(ids.size()));
        if (machine.room(chat,count) == Room::ready) {
            mp_choice best{};                   // always the best token
            best.top_p = 1;
            machine.read(chat,ids.data(),count,int(ids.size())-count,count == int(ids.size()),0,best,1);
            machine.wait([] { return false; });
        }
        machine.leave(chat);
        store.close(chat);
    }

    // ---- lines

    bool known(const Json & id) const { return std::any_of(asks.begin(),asks.end(),[&](const auto & a) { return a->id == id; }); }
    // Takes every line that has come. Called often, also while a prompt is read.
    void listen() {
        while (lines.waiting(0) && !(lines.ended && lines.lines.empty())) {
            std::string line;
            if (!lines.next(line)) return;
            if (!line.compare(0,9,"{\"cancel\"")) {
                const Json id = Json::parse(line).at("cancel");
                for (auto & a : asks) if (a->id == id && !a->done) a->left = true;
                for (auto i = later.begin(); i != later.end(); ++i) {
                    const Json req = Json::parse(*i);
                    if (!req.contains("max_tokens") || req.value("id",Json()) != id) continue;
                    later.erase(i);
                    Ask a;
                    a.id = id;
                    a.left = true;
                    send(result(a));
                    break;
                }
            } else later.push_back(line);
            forward();
        }
    }
    // Begins what may begin: requests with a number at once, everything else when nothing runs.
    void forward() {
        while (!later.empty()) {
            const Json req = Json::parse(later.front());
            const bool side = req.contains("max_tokens") && !req.value("id",Json()).is_null() && !known(req.at("id")) &&
                              std::none_of(asks.begin(),asks.end(),[](const auto & a) { return a->id.is_null(); });
            if (!side && !asks.empty()) return;
            later.pop_front();
            if (req.contains("max_tokens")) begin(req);
            else set(req);
        }
    }
    void set(const Json & req) {
        const auto reply = [&](Json line) { if (req.contains("id")) line["request"] = req.at("id"); send(line); };
        if (req.contains("beginning")) {
            standing = machine.continues() ? req.at("beginning") : Json();
            forget_beginning();
            reply({{"beginning",!standing.is_null()}});
        } else if (req.contains("chats_folder")) {
            write_ms = req.value("rest_ms",5000);
            if (!machine.continues()) return reply({{"invalid","chats of this model are not kept yet"}});
            files.use(req.at("chats_folder"),uint64_t(req.at("most_mb").get<int>()) << 20,around::made_with({made_of.model,made_of.draft},made_of.kernels)+" "+req.value("build",""));
            reply({{"chats_folder",files.list.size()},{"usable",std::count_if(files.list.begin(),files.list.end(),[](const auto & f) { return f.number != 0; })}});
        } else if (req.value("reset",false)) {
            store.clear();
            if (!req.value("keep_files",false)) files.clear();
            told.clear();
            ahead_n = 0;
            forget_beginning();
            reply({{"reset",true}});
        } else reply({{"invalid","unknown line"}});
    }
    void begin(const Json & req) {
        auto a = std::make_unique<Ask>();
        a->id = req.value("id",Json());
        const auto refuse = [&](const char * why) { Json line = {{"invalid",why}}; if (!a->id.is_null()) line["request"] = a->id; send(line); };
        int opening = 0;
        a->input = words.tokenize(req,a->answer,opening);
        a->limit = req.at("max_tokens");
        a->stream = req.value("stream",false);
        a->eos = req.value("stop_eos",true);
        a->salt = req.value("cache_salt","");
        for (const auto & s : req.value("stop_texts",std::vector<std::string>())) if (!s.empty()) a->stops.list.push_back(s);
        a->mode = req.value("predictor","direct");
        auto & w = a->choice;
        w.temperature = req.value("temperature",0.0);
        w.top_p = req.value("top_p",1.0);
        w.min_p = req.value("min_p",0.0);
        w.top_k = req.value("top_k",0);
        w.seed = req.value("seed",uint64_t(0));
        if (a->eos) { w.ends_count = int(ends.size()); std::copy(ends.begin(),ends.end(),w.ends); }
        const int room = req.value("chats_mb",0);
        a->keeps = room != 0 && machine.continues();
        if (!a->keeps) a->salt = std::string(1,0)+std::to_string(++single);        // it shares only the template's own beginning
        a->ahead_part = a->keeps ? std::clamp(req.value("read_ahead",0),0,context) : 0;
        if (a->ahead_part && req.contains("messages")) { a->messages = req.at("messages"); a->reasoning = req.value("reasoning","raw"); }
        if (req.value("audit",false) || req.value("exact",false) || req.value("cache_mb",0)) return refuse("this engine has fast mode only");
        if (!(w.temperature >= 0 && w.top_p > 0 && w.top_p <= 1 && w.min_p >= 0 && w.min_p <= 1 && w.top_k >= 0)) return refuse("invalid temperature, top_k, top_p or min_p");
        if (a->input.empty() || a->limit <= 0 || int(a->input.size()) > context-a->limit) return refuse("prompt and output exceed context or empty input");
        for (int id : a->input) if (id < 0 || id >= info.vocab) return refuse("invalid input token");
        if (room) wanted = room < 0 ? CHATS_AUTO : size_t(room) << 20;
        asked = true;
        a->turn.left = int(a->input.size());
        a->ahead = std::exchange(ahead_n,0);
        asks.push_back(std::move(a));
    }

    // ---- answers

    // last: of those that came together. Reading the answer's parts costs time, so after the first visible text it happens once for all of them.
    void emit(Ask & a, int id, bool last) {
        a.out.push_back(id);
        if (a.stops.found) return;
        if (a.out.size() == 1) { a.first = Clock::now(); a.first_ms = ms(a.started); }
        if (a.eos && words.ends(id)) {              // it counts as a token and has no text
            if (a.answer.active) a.answer.add(words.vocab,id,"");
            a.stopped = a.done = true;
            return;
        }
        std::string piece = words.piece(id);
        a.text += piece;
        Json parts = Json::object();
        if (a.answer.active) {
            a.answer.add(words.vocab,id,piece);
            if (!a.silent) a.answer.rested = {};            // the first visible text never waits for a later round
            if (!a.silent || ((a.stream || !a.stops.list.empty()) && last)) parts = a.answer.read(false);
            if (!a.silent && !parts.empty()) learn(a);
            parts = through(a,parts,false);
        }
        else if (!a.stops.list.empty()) a.shown += piece = a.stops.pass(piece,false);
        if (a.stops.found) { a.counted = int(a.out.size()); a.stopped = a.done = true; }
        if (a.stream) {
            Json event = {{"bytes",std::vector<uint8_t>(piece.begin(),piece.end())},{"id",id}};
            if (a.answer.active) event["parts"] = parts;
            if (!a.id.is_null()) event["request"] = a.id;
            send(event);
        }
        if (int(a.out.size()) >= a.limit) a.done = true;
    }
    // The part of an answer that stop texts let through. They look only at what comes behind the reasoning.
    Json through(Ask & a, Json parts, bool complete) {
        if (a.stops.list.empty()) return parts;
        const std::string content = a.stops.pass(parts.value("content",""),complete);
        parts.erase("content");
        if (!content.empty()) parts["content"] = content;
        a.shown += content;
        return parts;
    }
    // Chat models begin an answer with tokens that nobody sees. The next answer most likely begins with the same, so they are checked with its prompt.
    void learn(Ask & a) {
        a.silent = int(a.out.size());
        a.seen_ms = ms(a.started);
        Ids now(a.out.begin(),a.out.end()-1);
        now.resize(std::min(now.size(),size_t(MP_ROWS-1)));
        const auto same = std::mismatch(now.begin(),now.end(),head.begin(),head.end()).first;
        markup = head.empty() ? now : Ids(now.begin(),same);
        head = now;
    }
    Json result(Ask & a) {
        if (a.answer.active) {
            const Json rest = through(a,a.answer.read(true),true);
            if (a.stream && !rest.empty()) {
                Json event = {{"bytes",Json::array()},{"parts",rest}};
                if (!a.id.is_null()) event["request"] = a.id;
                send(event);
            }
        }
        else if (const std::string rest = a.stops.pass("",true); !rest.empty()) {
            a.shown += rest;
            if (a.stream) {
                Json event = {{"bytes",std::vector<uint8_t>(rest.begin(),rest.end())}};
                if (!a.id.is_null()) event["request"] = a.id;
                send(event);
            }
        }
        if (a.stops.found && !a.counted) { a.counted = int(a.out.size()); a.stopped = true; }       // the last part of the text had it
        Json widths = Json::object();
        for (int i = 1; i <= MP_ROWS; ++i) if (a.widths[i]) widths[std::to_string(i)] = a.widths[i];
        const int n = int(a.input.size()), made = a.counted ? a.counted : int(a.out.size()), accepted = std::max(0,made-1-a.rounds);
        rusage usage{};
        getrusage(RUSAGE_SELF,&usage);
        Json line = {
            {"text",a.stops.list.empty() || a.answer.active ? a.text : a.shown},{"input_ids",a.input},{"tokens",Ids(a.out.begin(),a.out.begin()+made)},{"finish_reason",a.left ? "cancelled" : a.stopped ? "stop" : "length"},
            {"stats",{
                {"predictor","own"},{"asked",a.mode},{"prompt_n",n},{"cache_n",a.held},{"held_n",a.held},{"ahead_n",a.ahead},{"from_file",a.filed > 0},{"file_n",a.filed},{"file_ms",a.file_ms},{"fresh_n",n-a.held},{"predicted_n",made},{"again_n",a.again},{"markup_n",a.guessed},
                {"draft_n",a.rows-a.rounds},{"accepted_n",accepted},{"widths",widths},{"rounds",a.rounds},{"shared_rounds",a.shared},{"breaks",a.breaks},{"rests",a.rests},
                {"prompt_ms",a.prompt_ms},{"sent_ms",a.sent_ms},{"first_ms",a.first_ms},{"seen_ms",a.seen_ms},{"decode_ms",a.decode_ms},
                {"prompt_tps",!a.held && a.prompt_ms > 0 ? Json(1000.0*n/a.prompt_ms) : Json()},
                {"decode_tps",made > 1 && a.decode_ms > 0 ? Json(1000.0*(made-1)/a.decode_ms) : Json()},
                {"files_n",files.list.size()},{"chats_n",store.resting()},{"chats_bytes",store.total+machine.state_bytes()},{"peak_rss_bytes",usage.ru_maxrss},{"wall_ms",ms(a.started)}
            }}
        };
        if (a.answer.active) line["message"] = {{"reasoning_content",a.answer.reasoning},{"content",a.stops.list.empty() ? a.answer.content : a.shown}};
        if (!a.id.is_null()) line["request"] = a.id;
        return line;
    }
    // The answer goes out at once. Its chat rests when nothing of it is under way any more.
    void finish(Ask & a) {
        a.done = true;
        if (!a.out.empty()) a.decode_ms = std::chrono::duration<double,std::milli>(Clock::now()-a.first).count();
        send(result(a));
        if (a.messages.is_null() || a.left || a.out.empty()) return;
        // Programs send answers back with their reasoning or without. This one goes on as it did before.
        const bool whole = std::any_of(a.messages.begin(),a.messages.end(),[](const Json & m) { return !m.value("reasoning_content","").empty(); });
        Json message = {{"role","assistant"},{"content",!a.stops.list.empty() ? a.shown : a.answer.active ? a.answer.content : a.text}};
        if (whole && a.answer.active) message["reasoning_content"] = a.answer.reasoning;
        a.messages.push_back(message);
        told.push_front({std::move(a.messages),a.reasoning,a.salt,a.input,a.ahead_part});
        if (told.size() > AHEAD_CHATS) told.pop_back();
    }
    void rest(Ask & a, bool keep) {
        if (a.chat) machine.leave(*a.chat);
        if (a.chat && keep && machine.continues() && a.chat->length()) {
            if (a.given < int(a.input.size())) store.point(*a.chat);        // it stopped in its prompt and may go on from there
            store.rest(*a.chat);
        }
        else if (a.chat) store.close(*a.chat);
        a.chat = nullptr;
    }

    // ---- work

    void absorb(const std::function<bool()> & stop = {}) {
        const auto whose = flights.front();
        const auto all = machine.wait(stop ? stop : [] { return false; });
        flights.pop_front();
        for (Ask * a : whose) --a->flying;
        for (const Done & d : all) {
            Ask & a = **std::find_if(whose.begin(),whose.end(),[&](Ask * x) { return x->chat == d.chat; });
            if (a.done) continue;                   // its answer ended in the round before
            const int had = a.chat->length();
            const bool wrote = !reading;
            if (wrote) {
                ++a.rounds;
                a.rows += d.rows;
                ++a.widths[std::min(d.rows,int(MP_ROWS))];
                a.shared += all.size() > 1;
            } else {
                a.prompt_ms += d.ms;
                if (d.rows) { a.rows += d.rows-1; a.guessed = int(d.tokens.size())-1; }
                if (d.stopped) { a.given = had; ++a.breaks; a.turn.left = a.whole()-a.given; continue; }
            }
            if (a.left) { if (!wrote) take(a,a.given-had); continue; }
            if (!wrote) {
                take(a,a.given-had);
                a.turn.left = a.whole()-a.given;
                if (a.out.empty() && a.given == int(a.input.size())) store.point(*a.chat);
                else if (a.fork && a.chat->length() == a.fork) store.point(*a.chat,true);
            }
            for (size_t i = 0; i < d.tokens.size() && (!a.done || a.stops.found); ++i) emit(a,d.tokens[i],i+1 == d.tokens.size());
            if (d.tokens.empty()) { check(!wrote,"a round without a token"); continue; }
            a.given = a.whole();
            take(a,a.given-1-a.chat->length());       // all but the newest, which the next round begins with
            if (a.done) finish(a);
        }
    }
    void take(Ask & a, int count) {
        if (count <= 0) return;
        const Ids ids = a.part(a.chat->length(),count);
        store.accept(*a.chat,ids.data(),count);
    }
    void land() { while (!flights.empty()) absorb(); }

    // What a new request wants of the engine. It may come while the engine asks whether to stop a piece, and then the engine can't be called.
    void settle() {
        if (wanted) store.bound(std::exchange(wanted,0));
        for (auto & a : asks) if (!std::exchange(a->told,true)) machine.soon(a->input,0);
    }
    // Ends and begins chats. Both only when nothing of them is under way.
    void arrange() {
        settle();
        for (auto & a : asks) if (a->left && !a->done) finish(*a);
        if (std::any_of(asks.begin(),asks.end(),[](const auto & a) { return (a->done && a->flying) || (!a->chat && !a->done && !a->parked); })) land();
        for (auto i = asks.begin(); i != asks.end();) {
            if (!(*i)->done || (*i)->flying) { ++i; continue; }
            rest(**i,(*i)->keeps);
            if (last == &(*i)->turn) last = nullptr;
            i = asks.erase(i);
            for (auto & a : asks) a->parked = false;
        }
        for (auto & a : asks) {
            if (a->chat) continue;
            if (a->parked) break;                   // who came later waits behind it
            const Ids text = a->part(0,a->whole());
            if (a->keeps) bring(*a,text);
            const auto got = store.open(text,a->salt);
            a->chat = got.chat;
            a->given = got.kept;
            a->fork = got.fork;
            a->turn.left = a->whole()-a->given;
            if (a->out.empty()) a->held = a->given;
            else a->again += a->turn.left-1;
        }
    }

    bool refuse(Ask & a) {
        Json line = {{"invalid","this text needs more memory than all chats may have together"}};
        if (!a.id.is_null()) line["request"] = a.id;
        send(line);
        a.done = true;
        return false;
    }

    // One piece or one round of whoever has the turn. False: nobody could go on.
    bool step() {
        struct Player { Turn * turn; Ask * reader; };
        std::vector<Player> players;
        std::vector<Ask *> writing;
        for (auto & a : asks) {
            if (!a->chat || a->done || !machine.seat(*a->chat)) continue;
            if (!a->writes()) players.push_back({&a->turn,a.get()});
            else writing.push_back(a.get());
        }
        const bool joint = info.together > 1;
        if (joint && !writing.empty()) players.push_back({&writers,nullptr});
        if (!joint) for (Ask * a : writing) players.push_back({&a->turn,a});
        if (players.empty()) return false;
        std::vector<Turn *> turns;
        for (const auto & p : players) turns.push_back(p.turn);
        int me = -1;
        for (size_t i = 0; i < turns.size(); ++i) if (turns[i] == last) me = int(i);
        const bool over = ms(slice) >= span;
        int left = 0;                           // of the shortest question
        for (const Turn * t : turns) if (t->left && (!left || t->left < left)) left = t->left;
        const double cost = pieces.cost(left);
        const bool fits = left && left <= TurnRule::SHORT && cost && read_ms+cost <= TurnRule::pause();
        int next = TurnRule::next(turns,me,over || me < 0,read_ms > 0 && !fits);
        for (size_t tries = 0; tries < players.size(); ++tries, next = (next+1)%int(players.size())) {
            if (next != me || over) {
                if (players.size() > 1) TurnRule::pass(turns,next);
                if (next != me) for (Ask * a : asks_of(me < 0 ? nullptr : last)) a->rests += a->chat && !a->done;
                slice = Clock::now();
                span = read_ms > 0 ? std::min(read_ms,TurnRule::slice()) : TurnRule::slice();      // as long as what was read before it
                last = turns[next];
                me = next;
            }
            const Player & p = players[next];
            const bool reads = p.reader && !p.reader->writes();
            const auto t = Clock::now();
            if (!(reads ? piece(*p.reader,players.size() > 1,!writing.empty()) : round(p.reader ? std::vector<Ask *>{p.reader} : writing))) continue;
            read_ms = reads ? read_ms+std::max(1e-3,ms(t)) : 0;
            return true;
        }
        return false;
    }
    std::vector<Ask *> asks_of(const Turn * turn) {
        std::vector<Ask *> found;
        for (auto & a : asks) if (turn && (&a->turn == turn || (turn == &writers && a->writes()))) found.push_back(a.get());
        return found;
    }

    // A short new question ends a long piece of another one. What that had done is lost, so as long as somebody waits, pieces are small.
    bool pressed(const Ask & a, int count) const {
        return count > pieces.most(TurnRule::slice()) && std::any_of(asks.begin(),asks.end(),[&](const auto & b) {
            return b.get() != &a && !b->chat && !b->done && int(b->input.size()) <= TurnRule::SHORT && int(b->input.size()) < a.whole()-a.chat->length(); });
    }
    bool piece(Ask & a, bool others, bool written) {
        land();                 // the piece's time is measured, and stopping it must not wait for rounds behind it
        const bool waits = others || std::any_of(asks.begin(),asks.end(),[](const auto & b) { return !b->chat; });
        const int rest = a.whole()-a.given;
        int count = a.fork > a.given ? std::min(rest,a.fork-a.given) : rest, guesses = 0;
        if (count == rest && a.out.empty() && a.answer.active && GUESS) guesses = std::min(int(markup.size()),a.limit-1);
        int most = machine.cut(*a.chat,count+guesses,guesses);
        if (waits) most = std::min(most,pieces.most(written ? TurnRule::pause() : TurnRule::slice()));
        if (count+guesses > most) { count = std::min(count-(guesses > 0),most); guesses = 0; }      // the last piece keeps a token for them
        for (Room room; (room = machine.room(*a.chat,count+guesses)) != Room::ready; count = std::max(1,count/2), guesses = 0) {       // fewer may still fit
            if (room == Room::later) return false;
            if (count == 1) return refuse(a);
        }
        Ids ids = a.part(a.given,count);
        ids.insert(ids.end(),markup.begin(),markup.begin()+guesses);
        a.given += count;
        a.flying = 1;
        flights.push_back({&a});
        const int broken = a.breaks;
        const auto t = Clock::now();
        if (!a.sent_ms) a.sent_ms = ms(a.started);
        machine.read(*a.chat,ids.data(),int(ids.size()),a.whole()-a.given,a.given == a.whole(),guesses,a.choice,a.limit-int(a.out.size()));
        reading = true;
        absorb([&] { listen(); return a.left || pressed(a,count); });
        reading = false;
        if (a.breaks == broken) pieces.took(count,ms(t));
        return true;
    }
    // Who shares the rounds of this slice. If not all fit, those who waited longest.
    std::vector<Ask *> group(std::vector<Ask *> all) {
        if (int(all.size()) <= info.together) return all;
        const bool fits = chosen_at == slice && std::all_of(chosen.begin(),chosen.end(),[&](Ask * a) { return std::count(all.begin(),all.end(),a); });
        if (fits) return chosen;
        std::stable_sort(all.begin(),all.end(),[](Ask * a, Ask * b) { return a->served < b->served; });
        all.resize(info.together);
        for (Ask * a : all) a->served = ++served;
        chosen_at = slice;
        return chosen = all;
    }
    bool round(const std::vector<Ask *> & writing) {
        const auto all = group(writing);
        while (int(flights.size()) < info.ahead) {
            std::vector<Ask *> go;
            for (Ask * a : all) {
                // Who surely ends with what is under way needs no other round.
                if (a->done || int(a->out.size())+a->flying >= a->limit) continue;
                const Room room = machine.room(*a->chat,info.rows);
                if (room == Room::ready) go.push_back(a);
                else if (room == Room::never && !a->flying) refuse(*a);
            }
            if (go.empty() || (!flights.empty() && go != flights.back())) break;       // another group begins when nothing is under way
            std::vector<Machine::Next> chats;
            for (Ask * a : go) { chats.push_back({a->chat,&a->choice,a->out.back(),a->limit-int(a->out.size())}); ++a->flying; }
            flights.push_back(go);
            machine.round(chats);
        }
        if (flights.empty()) return false;
        absorb();
        return true;
    }

    // ---- chats in files, if the user names a folder

    // If a file has much more of this text than memory, it becomes a chat that rests, and open() goes on from there.
    void bring(Ask & a, const Ids & text) {
        if (files.folder.empty()) return;
        const auto t = Clock::now();
        int kept = 0;
        const auto i = files.find(text,a.salt,store.known(text,a.salt)+FILE_MIN,kept);
        if (i == files.list.end() || !files.load(i,kept)) return;
        a.filed = kept;
        a.file_ms = ms(t);
    }
    // A chat that is too short to be brought back gets no file.
    bool unwritten(const Chat & c) const { return !c.running && !c.fixed && !c.written && c.length() > FILE_MIN; }
    bool unwritten() const { return !files.folder.empty() && std::any_of(store.list.begin(),store.list.end(),[&](const Chat & c) { return unwritten(c); }); }
    // The chats that rest, the one used last first. What stop() interrupts is written anew later.
    template <class F> void write(F stop) {
        std::vector<Chat *> all;
        for (auto & c : store.list) if (unwritten(c)) all.push_back(&c);
        std::sort(all.begin(),all.end(),[](const Chat * a, const Chat * b) { return a->used > b->used; });
        for (Chat * c : all) if (!files.write(*c,stop)) return;
    }

    // ---- read while nothing else is to do: the last answers as the next questions will repeat them, and the template's own beginning

    // The next question of a chat repeats the last answer, often without its reasoning, so those tokens have to be read again. What follows
    // an answer is found by asking the template for two different next questions. A line that comes ends the piece under way.
    void read_ahead() {
        const Told t = told.front();
        const auto done = [&] { told.pop_front(); };
        if (std::none_of(store.list.begin(),store.list.end(),[&](const Chat & c) {
            return !c.fixed && c.salt == t.salt && c.length() >= int(t.input.size()) && std::equal(t.input.begin(),t.input.end(),c.ids.begin()); })) return done();
        Ids ids;
        int end = 0;
        try {
            for (const char * next : {"x","1 y"}) {
                Answer answer;
                int opening = 0;
                Json req = {{"messages",t.messages},{"reasoning",t.reasoning}};
                req["messages"].push_back({{"role","user"},{"content",next}});
                const Ids made = words.tokenize(req,answer,opening);
                end = int(std::mismatch(ids.begin(),ids.end(),made.begin(),made.end()).first-ids.begin());
                ids = made;
            }
        } catch (const std::exception &) { return done(); }        // a template that wants other messages
        ids.resize(std::min<size_t>(ids.size(),end+1));     // one more, because open() leaves the last one to read
        if (end >= int(ids.size()) || end >= context || end-store.known(ids,t.salt) < AHEAD_MIN) return done();
        const auto got = store.open(ids,t.salt);
        Chat & chat = *got.chat;
        bool room = true;
        while (chat.length() < end && !lines.waiting(0)) {
            const int count = std::min(machine.cut(chat,end-chat.length()),t.part);
            if (!(room = machine.room(chat,count) == Room::ready)) break;
            machine.read(chat,ids.data()+chat.length(),count,end-chat.length()-count,false,0,{},1);
            if (machine.wait([&] { return lines.waiting(0); }).front().stopped) break;
            store.accept(chat,ids.data()+chat.length(),count);
            ahead_n += count;
        }
        const bool whole = chat.length() == end;
        if (chat.length() > got.kept) store.point(chat);        // the next question goes on from here
        if (chat.points.empty()) store.close(chat);             // it only shares what another one has
        else store.rest(chat);
        if (whole || !room) done();
    }

    void prepare() {
        Ids ids;
        try {
            Answer answer;
            int opening = 0;
            Json ask = standing;
            ask["messages"] = Json::array({{{"role","user"},{"content","x"}}});
            ids = words.tokenize(ask,answer,opening);
            ids.resize(opening+1);              // and the token behind it, which stays unread
        } catch (const std::exception &) { ids.clear(); }           // no template, or one that wants other messages
        if (int(ids.size()) <= OPENING_MIN) { standing = nullptr; return; }
        if (ids == tried) return;
        forget_beginning();             // the one of yesterday
        tried = ids;
        Chat & chat = *store.open(ids).chat;
        while (chat.length()+1 < int(ids.size())) {
            const int count = std::min(machine.cut(chat,int(ids.size())-1-chat.length()),OPENING_PIECE);
            if (machine.room(chat,count) != Room::ready) { store.close(chat); return; }
            machine.read(chat,ids.data()+chat.length(),count,int(ids.size())-1-chat.length()-count,false,0,{},1);
            machine.wait([] { return false; });
            store.accept(chat,ids.data()+chat.length(),count);
        }
        store.point(chat);
        store.rest(chat);
        chat.fixed = true;
    }
    void forget_beginning() {
        tried.clear();
        for (auto & c : store.list) if (c.fixed) { store.close(c); return; }
    }

    // Until a line comes: what makes later questions faster, each after its own rest, the soonest first.
    void idle() {
        const auto since = Clock::now();
        double looked = 0;                      // for the template's beginning, whose date may change
        while (!lines.waiting(0)) {
            double next = INFINITY;
            const auto due = [&](double at) { next = std::min(next,at); return ms(since) >= at; };
            if (!told.empty() && due(AHEAD_REST)) read_ahead();
            else if (!standing.is_null() && due(looked+(!tried.empty() ? standing.value("every_ms",60000) : asked ? standing.value("rest_ms",500) : 0))) { prepare(); looked = ms(since); }
            else if (unwritten() && due(write_ms)) write([&] { return lines.waiting(0); });
            else lines.waiting(next == INFINITY ? -1 : std::max(1,int(std::ceil(next-ms(since)))));
        }
    }

    void run() {
        for (;;) {
            if (asks.empty()) {
                if (later.empty()) {
                    idle();
                    std::string line;
                    if (!lines.next(line)) {
                        const auto t = Clock::now();
                        if (unwritten()) write([&] { return ms(t) > END_MS; });
                        return;
                    }
                    if (line.compare(0,9,"{\"cancel\"")) later.push_back(line);       // else its request has ended already
                }
                forward();
                continue;
            }
            listen();
            arrange();
            if (asks.empty()) { forward(); continue; }
            if (step()) continue;
            if (std::any_of(asks.begin(),asks.end(),[](const auto & a) { return a->done; })) continue;
            // All wait for room. The one that came last makes some and goes on later from its own text.
            land();
            const auto newest = std::find_if(asks.rbegin(),asks.rend(),[](const auto & a) { return bool(a->chat); });
            check(newest != asks.rend() && std::count_if(asks.begin(),asks.end(),[](const auto & a) { return bool(a->chat); }) > 1,"no room for a single chat");
            ++(*newest)->rests;
            (*newest)->parked = true;
            rest(**newest,true);
        }
    }
};

}  // namespace

int main(int argc, char ** argv) try {
    if (argc < 3) return 2;
    llama_log_set([](ggml_log_level level, const char * text, void *) { if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text,stderr); },nullptr);
    llama_backend_init();
    {
        const auto t = Clock::now();
        // The engine's kernels lie beside this program. engine.py says where the draft's file is, and the Core ML models for long prompts, if this
        // chip and its macOS can use them.
        char self[4096];
        uint32_t size = sizeof self;
        check(!_NSGetExecutablePath(self,&size),"where is this program?");
        const auto here = std::filesystem::path(self).parent_path();
        const auto setting = [](const char * name, std::string usual) { const char * v = std::getenv(name); return v ? std::string(v) : usual; };
        Worker worker({setting("MP_KERNELS",here/"kernels"),argv[1],setting("MP_DRAFT_MODEL",""),setting("MP_MODELS",setting("MP_SHARE",""))},std::stoi(argv[2]));
        const auto & info = worker.info;
        send({{"protocol",2},{"engine","own"},{"route_depths",false},{"beginning",worker.machine.continues()},{"chats_folder",worker.machine.continues()},{"cancel",true},{"turns",true},{"samples",true},{"stop_texts",true},{"together",info.together},{"rows",info.rows},
              {"architecture",info.architecture},{"hybrid",false},{"vocab",info.vocab},{"plugin",info.drafts ? "dflash2" : "none"},{"mtp",info.drafts != 0},{"max_depth",15},
              {"unproven_drafting","the fast engine"},{"left_out",worker.machine.left_out()},{"load_ms",ms(t)}});
        worker.run();
    }
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    send({{"error",e.what()}});
    return 1;
}
