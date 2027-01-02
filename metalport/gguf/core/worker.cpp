// The worker around our own engine. It reads the same lines as engine.cpp and writes the same ones, so the Python side takes either.
//
// It owns the chats' turns and the ends of their answers; the store (chats.h) their memory; the engine (machine.h) only reads pieces and runs rounds. Requests with a number run
// side by side: those that write share rounds if the engine can do that, a prompt is read in pieces in between, and a short new question goes
// first (turns.h). Requests without a number, and settings, wait until all others have ended.
#include "talk.h"
#include "machine.h"
#include "chat_files.h"
#include "turns.h"
#include "gguf.h"
#include "log.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <fstream>
#include <deque>
#include <filesystem>
#include <mach-o/dyld.h>
#include <map>
#include <sys/resource.h>
#include <sys/sysctl.h>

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
size_t chats_auto = size_t(1) << 30;    // bytes. Another number may lie beside this program, see chats-mb.txt in main()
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

// Text of one round that waits to be handed out, and how much the client had before it.
struct Said { int tokens = 0; size_t text = 0, shown = 0, reasoning = 0, content = 0; };
struct Aside { std::vector<Json> lines; Clock::time_point at = Clock::now(); Said before; bool visible = false; };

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
    Ids sent;                   // tokens of its piece under way, with guesses
    bool how = false;           // a test wants to know how the text was read
    std::vector<around::Chats::Step> repeat;        // and here it says how
    int hungry = 0;             // how often it had its turn, but there was no memory for its next piece
    bool parked = false;        // it made room for the others and waits until one of them has ended
    Turn turn;
    std::deque<Aside> aside;    // in order. Only while another prompt is read, never before the first visible text, and all of it goes out at the end
    Said said;                  // with what is in aside
    bool seen = false, begins = false, dropped = false;         // it has shown text. The next text begins a round. It was left while text waited
    int unsent = 0;             // tokens of what waited then
    int burst = 0;              // rounds ahead since the last large piece
    double pace = TurnRule::show(), aside_ms = 0;               // from one text to the next, and the longest that one waited
    Clock::time_point shown_at;

    Clock::time_point started = Clock::now(), first;
    int silent = 0;             // tokens of the answer before its first visible text
    int ahead = 0, filed = 0;   // tokens that were read ahead since the request before, and those that a file brought back
    double file_ms = 0;
    size_t above = 0;           // bytes above the limit of kept chats that it was given
    int held = 0, guessed = 0, rounds = 0, shared = 0, rows = 0, breaks = 0, rests = 0, again = 0, widths[MP_ROWS+1] = {};
    double prompt_ms = 0, rounds_ms = 0, first_ms = 0, decode_ms = 0, words_ms = 0, soon_ms = 0, sent_ms = 0, seen_ms = 0;       // words: when its tokens were there. soon: when the engine knew them. sent: when its chat had its memory and the engine gets its first piece. seen: when its first visible text was ready

    int whole() const { return int(input.size()+out.size()); }
    bool writes() const { return chat && given == whole(); }
    Ids part(int from, int count) const {
        Ids ids;
        for (int i = from; i < from+count; ++i) ids.push_back(i < int(input.size()) ? input[i] : out[i-input.size()]);
        return ids;
    }
};

// Rows of a round for all chats together. Older engines have no such limit of their own.
template <class T> auto most_of(const T & i, int) -> decltype(i.most) { return i.most; }
template <class T> int most_of(const T &, long) { return MP_ROWS; }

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
    Clock::time_point relieved;                 // when memory was looked at
    int tight = 1, dropped = 0;                 // what macOS said, and chats that left for it since the start
    static constexpr int HUNGRY = 3;
    FILE * const trace = std::getenv("MP_TRACE") ? std::fopen(std::getenv("MP_TRACE"),"w") : nullptr;      // each piece and round with its time, for tests
    const Clock::time_point began = Clock::now();
    const bool NOTE = std::getenv("MP_NOTE_STEPS");         // chats remember how they were read: {"how":true} says it, {"repeat":[[at,[ids]],...]} reads in the same steps. Only for tests
    Clock::time_point shared_at = Clock::now();
    const bool HAND_OUT = !std::getenv("MP_HAND_OUT") || std::atoi(std::getenv("MP_HAND_OUT"));        // 0: no text ever waits
    // MP_ALIVE_MS: so long there may be no line while a request is open. Then {"alive":N} goes out. N is how many tokens have been
    // read and written in all, and only grows when a piece or a round has really ended. So the server sees whether anything gets on. Without it, as for older servers: never
    const double alive_ms = std::getenv("MP_ALIVE_MS") ? std::atof(std::getenv("MP_ALIVE_MS")) : 0;
    void alive() const { if (alive_ms > 0 && ms(said_at) >= alive_ms) send({{"alive",handled}}); }
    uint64_t handled = 0;
    bool ahead = false;                         // these rounds are ahead: their text waits
    double round_ms = 40;                       // of one round, about
    double large_ms = 0, short_ms = 0;          // of the last large piece, and of the short ones behind it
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
        words(f.model.c_str()), context(context), machine(f,context+AHEAD), store(machine.store), info(machine.info), made_of(f) {
        check(info.vocab == words.size(),"the engine and the words come from different models");
        markup = words.silent();
        markup.resize(std::min(markup.size(),size_t(MP_ROWS-1)));
        warm();
    }

    // The first state is used once before the first question, which would wait for new memory otherwise.
    void warm() {
        if (!info.state) return;
        Ids ids(8,0);
        try { Answer answer; int opening = 0; ids = words.tokenize({{"messages",Json::array({{{"role","user"},{"content","x"}}})}},answer,opening); } catch (const std::exception &) {}       // no template
        Chat & chat = *store.open(ids,std::string(1,0)).chat;
        const int count = std::min(machine.cut(chat,int(ids.size())),int(ids.size()));
        if (machine.room(chat,count) == Room::ready) {
            mp_choice best{};                   // always the best token
            best.top_p = 1;
            machine.read(chat,ids.data(),count,int(ids.size())-count,count == int(ids.size()),0,best,1);
            check(!machine.wait([] { return false; }).front().stopped,"a piece was given up");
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
                for (auto & a : asks) if (a->id == id && !a->done) { a->left = true; if (trace) std::fprintf(trace,"%.0f cancel %s\n",ms(began),id.dump().c_str()); }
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
            if (!machine.files()) return reply({{"invalid","chats of this model are not kept yet"}});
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
        a->words_ms = ms(a->started);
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
        if (room) wanted = room < 0 ? chats_auto : size_t(room) << 20;
        asked = true;
        a->how = req.value("how",false);
        if (req.contains("repeat")) for (const auto & s : req.at("repeat")) a->repeat.push_back({s.at(0).get<int>(),s.at(1).get<Ids>()});
        a->turn.left = int(a->input.size());
        a->ahead = std::exchange(ahead_n,0);
        if (asks.empty()) said_at = Clock::now();           // until now nobody waited for a line
        if (trace) std::fprintf(trace,"%.0f comes %s: %zu tokens, %d wanted\n",ms(began),a->id.dump().c_str(),a->input.size(),a->limit);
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
            if (!a.silent || (ahead && last)) a.answer.rested = {};            // the first visible text never waits for a later round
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
            tell(a,std::move(event),a.answer.active ? !parts.empty() : !piece.empty());
        }
        if (int(a.out.size()) >= a.limit) a.done = true;
    }
    void tell(Ask & a, Json event, bool visible) {
        const Said before = a.said;
        a.said = {int(a.out.size()),a.text.size(),a.shown.size(),a.answer.reasoning.size(),a.answer.content.size()};
        if (ahead && a.seen && !a.done) {
            if (a.aside.empty() || a.begins) { a.aside.push_back({}); a.aside.back().before = before; }
            a.begins = false;
            a.aside.back().visible |= visible;
            a.aside.back().lines.push_back(std::move(event));
            return;
        }
        hand_out(a,true);
        send(event);
        if (visible) { a.seen = true; a.shown_at = Clock::now(); }
    }
    // What is due of the text that waits, or all of it.
    void hand_out(Ask & a, bool all = false) {
        if (a.left) return;
        while (!a.aside.empty() && (all || ms(a.shown_at) >= a.pace || ms(a.aside.front().at) >= TurnRule::held())) {
            for (const auto & line : a.aside.front().lines) send(line);
            a.aside_ms = std::max(a.aside_ms,ms(a.aside.front().at));
            if (a.aside.front().visible) a.shown_at = Clock::now();
            a.aside.pop_front();
        }
    }
    void hand_out(bool all = false) { for (auto & a : asks) hand_out(*a,all); }
    // Who left has nothing of the text that waited: the answer ends with what was sent. Its chat may have read on. The next question only takes what its text has in common with it.
    void drop(Ask & a) {
        if (a.aside.empty()) return;
        const Said & s = a.aside.front().before;
        a.text.resize(s.text);
        a.shown.resize(s.shown);
        a.answer.reasoning.resize(s.reasoning);
        a.answer.content.resize(s.content);
        a.counted = s.tokens;
        a.dropped = true;
        a.unsent = int(a.out.size())-s.tokens;
        a.aside.clear();
    }
    static int texts(const Ask & a) { return int(std::count_if(a.aside.begin(),a.aside.end(),[](const Aside & s) { return s.visible; })); }
    // Rounds ahead for a piece of so many tokens.
    int wanted_texts(double cost) const { return int(std::ceil(1.1*cost/(TurnRule::show()-std::min(round_ms,TurnRule::show()/2)))); }
    bool ready(const Ask & a, int want) const {
        return !a.stream || a.left || texts(a) >= want || int(a.out.size())+a.flying >= a.limit || a.burst >= want+8;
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
        if (a.dropped) {}
        else if (a.answer.active) {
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
                {"draft_n",a.rows-a.rounds},{"accepted_n",accepted},{"widths",widths},{"rounds",a.rounds},{"shared_rounds",a.shared},{"breaks",a.breaks},{"rests",a.rests},{"aside_ms",a.aside_ms},{"unsent_n",a.unsent},
                {"prompt_ms",a.prompt_ms},{"rounds_ms",a.rounds_ms},{"words_ms",a.words_ms},{"soon_ms",a.soon_ms},{"sent_ms",a.sent_ms},{"first_ms",a.first_ms},{"seen_ms",a.seen_ms},{"decode_ms",a.decode_ms},
                {"prompt_tps",!a.held && a.prompt_ms > 0 ? Json(1000.0*n/a.prompt_ms) : Json()},
                {"decode_tps",made > 1 && a.decode_ms > 0 ? Json(1000.0*(made-1)/a.decode_ms) : Json()},
                {"files_n",files.list.size()},{"chats_n",store.resting()},{"chats_bytes",store.total+machine.state_bytes()},{"above_bytes",a.chat ? a.chat->above : a.above},{"pressure",tight},{"dropped_n",dropped},{"peak_rss_bytes",usage.ru_maxrss},{"wall_ms",ms(a.started)}
            }}
        };
        if (a.how && a.chat) { auto & how = line["how"] = Json::array(); for (const auto & s : a.chat->steps) if (s.at < n) how.push_back(Json::array({s.at,s.ids})); }
        if (a.answer.active) line["message"] = {{"reasoning_content",a.answer.reasoning},{"content",a.stops.list.empty() ? a.answer.content : a.shown}};
        if (trace) std::fprintf(trace,"%.0f ends %s: %d known, %d written, %d rounds\n",ms(began),a.id.dump().c_str(),a.held,made,a.rounds);
        line["switched_off"] = switched_off();
        if (!a.id.is_null()) line["request"] = a.id;
        return line;
    }
    // The answer goes out at once. Its chat rests when nothing of it is under way any more.
    void finish(Ask & a) {
        a.done = true;
        if (a.left) drop(a); else hand_out(a,true);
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
        if (!a.chat) return;
        const size_t above = a.chat->above;
        keep = keep && machine.continues() && a.chat->length();
        if (keep && (a.out.empty() || a.given < int(a.input.size()))) machine.point(*a.chat);      // it stopped in its prompt and may go on from there
        settled(*a.chat,keep);
        a.above = above;
        a.chat = nullptr;
    }
    // Nothing of it is under way any more.
    void settled(Chat & c, bool keep) {
        machine.leave(c);
        if (keep && !(info.state && c.points.empty())) store.rest(c); else store.close(c);
    }

    // ---- work

    void absorb(const std::function<bool()> & stop = {}) {
        relieve();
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
                a.rounds_ms += d.ms;            // of the whole round, also if others share it
                a.rows += d.rows;
                ++a.widths[std::min(d.rows,int(MP_ROWS))];
                a.shared += all.size() > 1;
            } else {
                a.prompt_ms += d.ms;
                if (d.rows) { a.rows += d.rows-1; a.guessed = int(d.tokens.size())-1; }
                if (d.stopped) { a.given = had; ++a.breaks; a.turn.left = a.whole()-a.given; continue; }
                handled += a.given-had;
            }
            handled += d.tokens.size();
            if (!wrote && NOTE) a.chat->steps.push_back({had,a.sent});
            if (a.left) { if (!wrote) take(a,a.given-had); continue; }
            if (!wrote) {
                take(a,a.given-had);
                a.turn.left = a.whole()-a.given;
                if (a.out.empty() && a.given == int(a.input.size())) machine.point(*a.chat);
                else if (a.fork && a.chat->length() == a.fork) machine.point(*a.chat,true);
            }
            a.begins = true;
            for (size_t i = 0; i < d.tokens.size() && (!a.done || a.stops.found); ++i) emit(a,d.tokens[i],i+1 == d.tokens.size());
            if (d.tokens.empty()) { check(!wrote,"a round without a token"); continue; }
            a.given = a.whole();
            take(a,a.given-1-a.chat->length());       // all but the newest, which the next round begins with
            if (wrote && NOTE) a.chat->steps.push_back({had,a.part(had,a.chat->length()-had)});
            if (a.done) finish(a);
        }
    }
    void take(Ask & a, int count) {
        if (count <= 0) return;
        const Ids ids = a.part(a.chat->length(),count);
        store.accept(*a.chat,ids.data(),count);
    }
    // macOS says when memory is short, also because of other programs: 1 normal, 2 a warning, 4 critical. MP_TEST_PRESSURE: a file with that number.
    static int pressure() {
        static const char * test = std::getenv("MP_TEST_PRESSURE");
        int level = 1;
        if (test) { std::ifstream(test) >> level; return level; }
        size_t size = sizeof(level);
        return sysctlbyname("kern.memorystatus_vm_pressure_level",&level,&size,nullptr,0) ? 1 : level;
    }
    // Then chats that rest go: one a second with a warning, all at once if it is critical. That is never silent, as their next questions take longer.
    // The Neural Engine's models load behind the start. Only a longer piece shows that they are there, so the log says when, or that it took too long.
    int neural_from = 0, neural_piece = 0;
    Clock::time_point neural_since;
    void await_neural(int from) { waits_for_it = true; neural_from = from; neural_piece = info.piece; neural_since = Clock::now(); }
    void neural() {
        mp_info now{};
        mp_about(machine.engine.at,&now);
        const double waited = ms(neural_since)/1e3;
        if (now.piece > neural_piece) std::fprintf(stderr,"Neural Engine: ready for prompts from %d tokens, %.1f s after the start\n",neural_from,waited);
        else if (waited > 60) std::fprintf(stderr,"Neural Engine: NOT ready 60 s after the start, the graphics chip reads alone\n");
        else return;
        neural_from = 0;
        reads_along = now.piece > neural_piece;
        machine.engine.info.piece = now.piece;
    }
    // The engine turns it off for good when it failed twice. Asked after every prompt. What is off stands in the last line of each answer.
    bool waits_for_it = false, reads_along = false;
    void look() {
        if (!waits_for_it || neural_from) return;
        mp_info now{};
        mp_about(machine.engine.at,&now);
        machine.engine.info.piece = now.piece;
        reads_along = now.piece > neural_piece;
    }
    Json switched_off() const { return waits_for_it && !neural_from && !reads_along ? Json::array({"Neural Engine"}) : Json::array(); }
    void relieve() {
        static const double every = std::getenv("MP_TEST_PRESSURE") ? 20 : 1000;
        if (ms(relieved) < every) return;
        relieved = Clock::now();
        if (neural_from) neural();
        const int level = pressure();
        if (level != tight) std::fprintf(stderr,"memory: macOS reports level %d, %d chats are kept in %.0f MB\n",level,store.resting(),double(store.total)/1e6);
        tight = level;
        if (level < 2) return;
        int gone = 0;
        if (level >= 4) { gone = store.resting(); store.clear(); }
        else gone = store.thin();
        if (!gone) return;
        dropped += gone;
        std::fprintf(stderr,"memory: %d of the kept chats left, %d stay in %.0f MB\n",gone,store.resting(),double(store.total)/1e6);
    }
    void land() { while (!flights.empty()) absorb(); }

    // What a new request wants of the engine. It may come while the engine asks whether to stop a piece, and then the engine can't be called.
    void settle() {
        if (wanted) store.bound(std::exchange(wanted,0));
        for (auto & a : asks) if (!std::exchange(a->told,true)) { machine.soon(a->input,store.known(a->input,a->salt)); a->soon_ms = ms(a->started); }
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
            if (a->chat && !a->done && !a->writes() && a->hungry >= HUNGRY) break;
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
        hand_out(a,true);
        Json line = {{"invalid","this text needs more memory than all chats may have together"}};
        if (!a.id.is_null()) line["request"] = a.id;
        send(line);
        a.done = true;
        return false;
    }

    // One piece or one round of whoever has the turn. False: nobody could go on.
    bool step() {
        alive();
        struct Player { Turn * turn; Ask * reader; };
        std::vector<Player> players;
        std::vector<Ask *> writing;
        bool held = false;              // somebody waits for memory too long already, so who came later reads nothing until then
        for (auto & a : asks) {
            if (!a->chat || a->done) continue;
            if (!a->writes() && held) continue;
            held = held || a->hungry >= HUNGRY;
            if (!machine.seat(*a->chat)) continue;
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
        // What passed since the last step is a part of everybody's fair share
        const double passed = ms(shared_at);
        shared_at = Clock::now();
        const auto there = std::count_if(asks.begin(),asks.end(),[](const auto & a) { return !a->done; });
        int readers = 0;
        bool hurry = false;
        for (auto & a : asks) {
            a->turn.hurry = false;
            if (a->done || a->writes()) continue;
            ++readers;
            a->turn.share += std::min(passed,ms(a->started))/double(there);
            const double alone = pieces.alone(a->whole()-a->held);
            a->turn.hurry = a->whole()-a->held > TurnRule::SHORT && alone && a->turn.share > TurnRule::HURRY*alone;
            if (a->turn.hurry) a->turn.behind = (a->turn.share+pieces.alone(a->whole()-a->given))/alone;
            hurry = hurry || a->turn.hurry;
        }
        hand_out(!readers);
        const bool over = ms(slice) >= span;
        int left = 0;                           // of the shortest question
        for (const Turn * t : turns) if (t->left && (!left || t->left < left)) left = t->left;
        const double cost = pieces.cost(left);
        const bool fits = left && left <= TurnRule::SHORT && cost && read_ms+cost <= TurnRule::pause();
        int next = TurnRule::next(turns,me,over || me < 0,read_ms > 0 && !fits,short_ms < large_ms);
        auto go = writing;
        const bool burst = HAND_OUT && !writing.empty() && players[next].reader && !players[next].reader->writes() && first_ahead(*players[next].reader,go);
        if (burst) for (size_t i = 0; i < players.size(); ++i) if (joint ? !players[i].reader : players[i].reader == go.front()) { next = int(i); last = turns[i]; me = next; break; }
        bool first = burst;
        for (size_t tries = 0; tries < players.size(); ++tries, next = (next+1)%int(players.size())) {
            const int waited = turns[next]->waited;
            if (!std::exchange(first,false) && (next != me || over)) {
                if (players.size() > 1) TurnRule::pass(turns,next);
                if (next != me) for (Ask * a : asks_of(me < 0 ? nullptr : last)) a->rests += a->chat && !a->done;
                slice = Clock::now();
                span = read_ms > 0 ? TurnRule::rest(read_ms,int(writing.size()),readers,hurry,HAND_OUT) : TurnRule::slice();
                last = turns[next];
                me = next;
            }
            const Player & p = players[next];
            const bool reads = p.reader && !p.reader->writes();
            const auto t = Clock::now();
            const bool large = reads && p.turn->left > TurnRule::SHORT;
            ahead = burst && !reads;
            const bool went = reads ? piece(*p.reader,players.size() > 1,!writing.empty()) : round(p.reader ? std::vector<Ask *>{p.reader} : burst ? go : writing);
            if (ahead) for (Ask * a : go) ++a->burst;
            ahead = false;
            if (!went) {
                turns[next]->waited = waited+1;         // it had nothing of this turn, so it isn't the last in the row now
                if (reads) ++p.reader->hungry;
                continue;
            }
            if (reads) p.reader->hungry = 0;
            if (trace) {
                std::fprintf(trace,"%.0f %s %.0f ms, %zu there, %zu write",ms(began)-ms(t),reads ? "piece" : burst ? "ahead" : "round",ms(t),asks.size(),writing.size());
                if (reads) std::fprintf(trace,", %s: %d of %d left, %.2f of its time alone%s",p.reader->id.dump().c_str(),p.turn->left,p.reader->whole(),p.turn->behind,p.turn->hurry ? ", late" : "");
                std::fputc('\n',trace);
                std::fflush(trace);
            }
            if (large) { large_ms = ms(t); short_ms = 0; }
            else if (reads) short_ms += ms(t);
            else round_ms = (3*round_ms+ms(t))/4;
            read_ms = reads ? read_ms+std::max(1e-3,ms(t)) : 0;
            return true;
        }
        return false;
    }
    // Whether those who write need more rounds before the next piece of this prompt. go: who takes part in the next one.
    bool first_ahead(const Ask & a, std::vector<Ask *> & go) const {
        const double cost = pieces.cost(std::min(a.whole()-a.given,largest(a,true,true)));
        if (read_ms+cost <= TurnRule::pause()) return false;
        const int want = wanted_texts(cost);
        std::vector<Ask *> all;
        for (Ask * w : go) if (!ready(*w,want)) all.push_back(w);
        if (all.empty()) return false;
        if (info.together <= 1 || int(go.size()) > info.together) go = all;
        return true;
    }
    // Tokens of its next piece at most.
    int largest(const Ask & a, bool others, bool written) const {
        const bool lost = a.turn.lost > 0.3*pieces.alone(a.whole()-a.held) && a.breaks;
        if (HAND_OUT) return written ? pieces.most(TurnRule::large()) : others || lost ? std::max(TurnRule::LARGE,pieces.most(TurnRule::large())) : INT_MAX;
        return written ? pieces.most(TurnRule::pause()) : others && a.breaks ? pieces.most(lost ? TurnRule::slice() : 2*TurnRule::slice()) : INT_MAX;
    }
    std::vector<Ask *> asks_of(const Turn * turn) {
        std::vector<Ask *> found;
        for (auto & a : asks) if (turn && (&a->turn == turn || (turn == &writers && a->writes()))) found.push_back(a.get());
        return found;
    }

    // A short new question ends a long piece of another one. What that had done is lost, so that ends when it was much.
    bool pressed(const Ask & a, int count) const {
        return count > pieces.most(TurnRule::slice()) && !(HAND_OUT && a.turn.lost > 0.3*pieces.alone(a.whole()-a.held)) && std::any_of(asks.begin(),asks.end(),[&](const auto & b) {
            return b.get() != &a && !b->chat && !b->done && int(b->input.size()) < a.whole()-a.chat->length() && (int(b->input.size()) <= TurnRule::SHORT || 2*int(b->input.size()) <= a.whole()-a.chat->length()); });
    }
    // Reads the whole prompt in the steps that another request had. Only for tests, and nobody else may be there.
    void same_way(Ask & a) {
        const auto steps = std::exchange(a.repeat,{});
        auto & c = *a.chat;
        const auto back = [&](int n) { check(n <= c.length() && (n == c.length() || !info.state),"these steps can't be repeated"); if (n < c.length()) store.cut(c,n); };
        back(0);
        for (const auto & s : steps) {
            const int n = int(s.ids.size());
            const bool last = &s == &steps.back();
            back(s.at);
            check(machine.room(c,n) == Room::ready,"no room for these steps");
            if (!last) {
                machine.read(c,s.ids.data(),n,1,false,0,a.choice,a.limit);
                check(!machine.wait([] { return false; }).front().stopped,"a piece was given up");
                if (NOTE) c.steps.push_back(s);
                store.accept(c,s.ids.data(),n);
                continue;
            }
            a.held = s.at;
            a.given = int(a.input.size());
            a.sent = s.ids;
            a.flying = 1;
            flights.push_back({&a});
            machine.read(c,s.ids.data(),n,0,true,s.at+n-a.given,a.choice,a.limit);
            reading = true;
            absorb();
            reading = false;
        }
    }
    bool piece(Ask & a, bool others, bool written) {
        ahead = HAND_OUT && written;
        land();                 // the piece's time is measured, and stopping it must not wait for rounds behind it
        ahead = false;
        if (!a.repeat.empty()) { same_way(a); return true; }
        const bool waits = others || std::any_of(asks.begin(),asks.end(),[](const auto & b) { return !b->chat; });
        const int rest = a.whole()-a.given;
        int count = a.fork > a.given ? std::min(rest,a.fork-a.given) : rest, guesses = 0;
        if (count == rest && a.out.empty() && a.answer.active && GUESS) guesses = std::min(int(markup.size()),a.limit-1);
        int most = machine.cut(*a.chat,count+guesses,guesses);
        most = std::min(most,largest(a,waits,written));
        if (count+guesses > most) { count = std::min(count-(guesses > 0),most); guesses = 0; }      // the last piece keeps a token for them
        for (Room room; (room = machine.room(*a.chat,count+guesses)) != Room::ready; count = count > 64 ? count/64*32 : std::max(1,count/2), guesses = 0) {       // fewer may still fit
            if (room == Room::later) return false;
            if (count == 1 && a.chat->start) {      // the system itself has no more memory, not even for one more block. Without the copy that it begins with there is more, but then it has to be read again
                store.anew(*a.chat);
                a.given = a.held = a.fork = 0;
                a.turn.left = a.whole();
                return piece(a,others,written);
            }
            if (count == 1) return refuse(a);
        }
        Ids ids = a.part(a.given,count);
        ids.insert(ids.end(),markup.begin(),markup.begin()+guesses);
        if (NOTE) a.sent = ids;
        a.given += count;
        a.flying = 1;
        flights.push_back({&a});
        const int broken = a.breaks;
        if (const double cost = pieces.cost(count); HAND_OUT && written && cost > TurnRule::pause()) for (auto & w : asks) if (w->writes() && !w->done) {
            w->burst = 0;
            w->pace = std::min(TurnRule::show(),(ms(w->shown_at)+1.05*cost)/std::max(1,texts(*w)));
        }
        const auto t = Clock::now();
        if (!a.sent_ms) a.sent_ms = ms(a.started);
        machine.read(*a.chat,ids.data(),int(ids.size()),a.whole()-a.given,a.given == a.whole(),guesses,a.choice,a.limit-int(a.out.size()));
        reading = true;
        absorb([&] {
            listen();
            for (auto & w : asks) if (w->left && !w->done && !w->flying) finish(*w);        // at once, not behind the piece
            hand_out();
            alive();
            return a.left || pressed(a,count);
        });
        reading = false;
        look();
        if (a.breaks == broken) pieces.took(count,ms(t)); else a.turn.lost += ms(t);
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
            if (go.empty() || (!flights.empty() && (go != flights.back() || machine.copies_wait()))) break;        // another group begins when nothing is under way, and so does a copy of a state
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
            if (NOTE) chat.steps.push_back({chat.length(),Ids(ids.begin()+chat.length(),ids.begin()+chat.length()+count)});
            store.accept(chat,ids.data()+chat.length(),count);
            ahead_n += count;
        }
        const bool whole = chat.length() == end;
        if (chat.length() > got.kept) machine.point(chat);      // the next question goes on from here
        settled(chat,!chat.points.empty());                     // or it only shares what another one has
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
            if (machine.room(chat,count) != Room::ready) { settled(chat,false); return; }
            machine.read(chat,ids.data()+chat.length(),count,int(ids.size())-1-chat.length()-count,false,0,{},1);
            check(!machine.wait([] { return false; }).front().stopped,"a piece was given up");
            if (NOTE) chat.steps.push_back({chat.length(),Ids(ids.begin()+chat.length(),ids.begin()+chat.length()+count)});
            store.accept(chat,ids.data()+chat.length(),count);
        }
        machine.point(chat);
        const bool there = !chat.points.empty();
        settled(chat,there);
        if (there) chat.fixed = true;
    }
    void forget_beginning() {
        tried.clear();
        for (auto & c : store.list) if (c.fixed) { store.close(c); return; }
    }

    // Until a line comes: what makes later questions faster, each after its own rest, the soonest first.
    void idle() {
        const auto since = Clock::now();
        double eased = 0;                       // for memory
        double seen = 0;                        // for the Neural Engine
        double looked = 0;                      // for the template's beginning, whose date may change
        while (!lines.waiting(0)) {
            double next = INFINITY;
            const auto due = [&](double at) { next = std::min(next,at); return ms(since) >= at; };
            if (!told.empty() && due(AHEAD_REST)) read_ahead();
            else if (!standing.is_null() && due(looked+(!tried.empty() ? standing.value("every_ms",60000) : asked ? standing.value("rest_ms",500) : 0))) { prepare(); looked = ms(since); }
            else if (unwritten() && due(tight > 1 ? 0 : write_ms)) write([&] { return lines.waiting(0); });
            else if (neural_from && due(seen+500)) { neural(); seen = ms(since); }
            else if (store.resting() && due(eased+(tight > 1 ? 1000 : 5000))) { relieve(); eased = ms(since); }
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

// A file beside this program that holds one whole number, with or without space around it. -1: no file. -2: something else is in it, or the number is outside.
int number_in(const std::filesystem::path & file, int least, int most) {
    std::ifstream f(file);
    if (!f) return -1;
    std::string word, more;
    if (!(f >> word) || f >> more || word.size() > 9 || word.find_first_not_of("0123456789") != std::string::npos) return -2;
    const int n = std::stoi(word);
    return n >= least && n <= most ? n : -2;
}
bool is_qwen4(const char * model) {
    gguf_init_params only{true,nullptr};
    gguf_context * g = gguf_init_from_file(model,only);
    const int64_t at = g ? gguf_find_key(g,"general.architecture") : -1;
    const bool yes = at >= 0 && !std::strncmp(gguf_get_val_str(g,at),"qwen4",5);
    if (g) gguf_free(g);
    return yes;
}

int main(int argc, char ** argv) try {
    if (argc < 3) return 2;
    common_log_set_verbosity_thold(-1);         // its warnings may hold text of an answer, and the server logs what comes from here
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
        const around::Files files{setting("MP_KERNELS",here/"kernels"),argv[1],setting("MP_DRAFT_MODEL",""),setting("MP_MODELS",setting("MP_SHARE",""))};
        // Before anybody else reads the files, so that a damaged or unknown one is refused at once and with a reason
        char why[1024] = "";
        if (mp_look(files.model.c_str(),files.draft.empty() ? nullptr : files.draft.c_str(),why,sizeof why) != MP_OK) throw std::runtime_error(why);
        // long-prompts.txt: from how many tokens on the Neural Engine helps to read a prompt of Qwen4. Only for that model, because Muse would obey the same setting.
        std::string neural;
        int from = 0;
        if (is_qwen4(argv[1])) {
            const int n = number_in(here/"long-prompts.txt",17,4096);
            if (const char * set = std::getenv("CORE_LONG")) { from = std::atoi(set); neural = "prompts from "+std::string(set)+" tokens, by CORE_LONG"; }
            else if (n > 0) { setenv("CORE_LONG",std::to_string(n).c_str(),1); from = n; neural = "prompts from "+std::to_string(n)+" tokens, by long-prompts.txt"; }
            else neural = n == -1 ? "off, no long-prompts.txt" : "off, long-prompts.txt doesn't hold a number from 17 to 4096";
        }
        Worker worker(files,std::stoi(argv[2]));
        const auto & info = worker.info;
        // chats-mb.txt: MB for kept chats and states, if nobody names another number. 64 to 65536. Only for a model whose running chats each have a state of fixed size (Qwen4),
        // as the same folder serves Muse, which keeps its own limit
        if (info.state) {
            if (const int mb = number_in(here/"chats-mb.txt",64,65536); mb > 0) { chats_auto = size_t(mb)*1000*1000; std::fprintf(stderr,"chats: at most %d MB, by chats-mb.txt\n",mb); }
            else if (mb == -2) std::fprintf(stderr,"chats: chats-mb.txt doesn't hold a number from 64 to 65536, so it's %.0f MB\n",double(chats_auto)/1e6);
        }
        // The same folder serves chips where the GPU reads faster alone, and macOS versions without what it takes. Nothing is switched off there, and nobody has to wait for it
        if (from && !info.neural) { from = 0; neural = "not used on this Mac, the graphics chip reads long prompts alone"; }
        if (!neural.empty()) std::fprintf(stderr,"Neural Engine: %s\n",neural.c_str());
        send({{"protocol",2},{"engine","own"},{"route_depths",false},{"beginning",worker.machine.continues()},{"chats_folder",worker.machine.files()},{"cancel",true},{"turns",true},{"alive",worker.alive_ms > 0},{"samples",true},{"stop_texts",true},{"together",info.together},{"rows",info.rows},{"most",most_of(info,0)},
              {"architecture",info.architecture},{"neural_engine",neural},{"hybrid",false},{"vocab",info.vocab},{"plugin",info.drafts ? "dflash2" : "none"},{"mtp",info.drafts != 0},{"max_depth",15},
              {"unproven_drafting","the fast engine"},{"left_out",worker.machine.left_out()},{"load_ms",ms(t)}});
        if (from) worker.await_neural(from);
        worker.run();
    }
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    send({{"error",e.what()}});
    return 1;
}
