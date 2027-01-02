// What every model needs: choosing the ways, loading the weights, and sending a check. A model's file adds its sizes, its chats, and the list of parts.
#pragma once
#include "engine.h"
#include <algorithm>
#include <cstring>
#include <memory>

namespace core {

struct Times { double total = 0, sent = 0, chip = 0, fetched = 0; int steps = 0, waits = 0; };       // ms, of the last check. fetched: the part of `sent` for values that the processor brings (n-gram rows)

// A chat's memory for keys and values lies in blocks of BLOCK tokens, one shelf of blocks for each kind of layer.
struct Shelf { size_t bytes; int window; };         // bytes of a token. window: how many rows a row sees, itself included. 0: all before it

// What belongs to a chat. A model adds what else it keeps. The last open rows can be taken back: the next check overwrites them.
struct Chat {
    const int room;                                 // most tokens
    int stored = 0, kept = 0, turn = 0;             // after the last whole check: tokens that count, its open rows that count, its place
    // For each shelf the addresses of its blocks, 0 where no row looks any more, and the blocks themselves. They are the chat's own, or lent for one
    // submission (engine_c.mm): the chip reads the table when it runs, so a submission under way needs a table of its own
    std::vector<Span> tables;
    std::vector<id<MTLResource>> held;
    explicit Chat(int room) : room(room) {}
    void own(Engine & engine, const std::vector<Shelf> & shelves);      // memory for all its tokens, one long stretch for each shelf
    virtual ~Chat() = default;
    virtual void forget() { stored = kept = turn = 0; }
    struct Extra { virtual ~Extra() = default; };
    std::unique_ptr<Extra> extra;                   // what a draft keeps for it
    // For tests: the memory of the tokens stored so far, always in the same order of pieces, so that a file made from it stays good
    virtual std::vector<std::pair<char *, size_t>> memory() const { fail("this chat can't be written to a file"); }
    void take_back(int rows) { need(rows >= 0 && rows <= kept, "only open rows can be taken back"); kept -= rows; stored -= rows; }
};
// A chat's rows in a check. open: they can still be taken back. parents: for each row the one it continues, always an earlier one (row 0: itself). Null: a chain
struct Part { Chat * chat; const int32_t * tokens; int count; bool open; const int * parents = nullptr; };

// What a draft adds behind a piece of a prompt. from: the piece's first row that it needs. streams: for each layer that the draft asked for (Model::lend), the
// stream before it, its rows from `first` of the piece on. Encoder::checks and guests are those of these rows
struct Follow {
    int from = 0;
    std::function<void(Encoder &, const Places & guests, const std::map<int, Span> & streams, int first)> steps;
};
using Stop = std::function<bool()>;                 // asked about every millisecond: true if nobody wants the piece any more

struct Choice { const char * part; const Way * at[WIDEST + 1] = {}; bool like(const Choice & o) const { return std::equal(at, at + WIDEST + 1, o.at); } };

struct Model {
    Engine & engine;
    File file;
    const bool exact;
    const int room;                                 // most tokens of a chat: a way that can't do so many is not chosen
    size_t resident = 0;                            // bytes of weights and places
    Times times;
    // For tests: values of all rows after a part, under the names that llama.cpp uses. The check then goes in pieces, so its times mean nothing
    std::function<void(const char * name, int layer, const float * values, int width)> watch;
    bool inside = false;                            // for tests: watch also gets values that llama.cpp has no name for
    int only = 0;                                   // for tests: so many of a chat's rows count, the others are only encoded, as in a round. 0: all

    Model(Engine & engine, const std::string & path, int room, bool exact) : engine(engine), file(path), exact(exact), room((room + 255)/256*256) {}
    virtual ~Model() = default;
    virtual std::unique_ptr<Chat> chat(bool own = true) = 0;            // own: with memory
    std::vector<Shelf> shelves;
    virtual int vocabulary() const = 0;
    const float * check(const std::vector<Part> & parts);       // scores [rows][vocabulary], valid until the next check
    const float * repeat(const std::vector<Part> & parts);      // the same without counting it
    // After a check whose rows were a tree: these of them stay, a path from row 0 on, and all others are taken back. In rounds the chip does that itself
    void keep(Chat & chat, const std::vector<int> & path);
    const float * read(Chat & chat, const int32_t * tokens, int count);         // a prompt, in pieces. Scores of its last token [vocabulary]
    // A piece of a prompt, at most piece(count) tokens, without waiting for it. Nothing else may be sent before `finish`, which waits, gives the scores of the
    // last token and counts the piece. If it was stopped, or the Neural Engine failed, there are no scores (null), and the chat has no more tokens than before. A long piece that all
    // units of the chip read together only begins in `finish`
    // guesses: so many of these tokens, the last ones, are guessed beginnings of the answer. `finish` then gives the scores of the last 1 + guesses tokens, and the
    // caller takes back what was wrong (Chat::take_back). So a likely beginning costs no check of its own
    void start(Chat & chat, const int32_t * tokens, int count, Follow follow = {}, int guesses = 0, bool scores = true);        // scores = false: more of the prompt follows and nobody looks at them, so finish may return old ones
    virtual bool can_guess() const { return false; }            // a state that can't be taken back would keep wrong guesses
    const float * finish(const Stop & stop = nullptr);
    int piece(int left, int stored) const { const int from = long_from(stored), n = left >= from ? longest_of(left) : 0; return n && (n >= from || n <= most) ? n : left <= most ? left : first_of(left); }       // tokens of the next piece behind so many stored ones, if so many are left
    virtual int longest_of(int left) const { return std::min(left, LONGEST); }     // the same for more tokens that all units read together
    virtual int first_of(int) const { return most; }            // the same for more than `most` tokens that the GPU reads alone
    int largest(int left, int stored) const { return std::min(left, left >= long_from(stored) ? LONGEST : most); }       // most tokens of any piece
    // The same for the whole rest of a prompt whose last tokens are guesses: they stay in one piece with the token in front of them
    int cut(int stored, int left, int guesses) const { const int n = piece(left, stored), rest = left - n; return rest > 0 && rest <= guesses ? std::max(1, left - 1 - guesses) : n; }
    // Tokens from which on a piece is read by all units of the chip together. -1: what is measured as best for this chip, or CORE_LONG
    int together = -1;
    int long_from(int stored) const { return together < 0 ? together_from(stored) : std::max(together, can_together() ? 1 : NEVER); }
    static constexpr int NEVER = 1 << 30;
    static constexpr int LONGEST = 4096;            // a longer piece would only need more memory
    // A check as a part of somebody else's submission, for Rounds: `each` rows for every chat, whose numbers and lines are written later. tokens: the most that
    // each chat can have by then, with these rows. Its scores are at score_place(). Chat::turn is that of the check before, here too
    void ride(Encoder & e, const std::vector<Chat *> & chats, int each, const std::vector<int> & tokens, Span checks, Span lines);
    virtual Span score_place() const = 0;
    // Some of a check may only the processor know, and it may depend on the tokens (Qwen4's n-gram rows). In a round the chip then waits at Encoder::pause, and `answer` runs on a thread of
    // its own as soon as the round before has ended, so beside the first layers. Nobody waits for the chip there, and only one answer is given at a time
    struct Question { Chat * chat; const Check * check; const Line * lines; const uint32_t * chosen; int count; };      // lines: the chat's. chosen: the tokens of the round before. Null: this is the first round
    virtual bool asks() const { return false; }
    virtual void answer(const std::vector<Question> &) {}
    virtual void early(const std::vector<Question> &) {}        // the same question while the chip still makes the guesses: only `chosen` and check->stored are there. The model may prepare what belongs to these tokens
    virtual void soon(const Chat &, const int32_t * /*tokens*/, int /*count*/) {}              // these tokens will come behind what the chat has: the processor may fetch what belongs to them. Changes nothing but the time
    virtual void ahead(const int32_t * /*text*/, size_t /*from*/, size_t /*count*/) {}         // the same for text[from] and following of any chat. Also while rounds are under way
    virtual void text(Chat &, int /*at*/, const int32_t * /*tokens*/, int /*count*/) {}         // tokens of the chat from place `at` on, if the model wants them. The same ones may come again
    virtual bool states() const { return false; }               // its chats keep states with two places (Check.turn)
    virtual bool neural_helps() const { return false; }         // this Mac's Neural Engine can read long prompts along, if CORE_LONG asks for it
    virtual size_t place() const { return 0; }                  // bytes of one of these places, all layers together
    virtual void lend_states(Chat &, Span) {}                       // a chat without memory of its own gets its states here, for the submissions that come: place 0, and place 1 behind it
    virtual bool trees() const { return true; }                 // guesses of a round may be a tree. Without, its parts take the faster way for chains in rounds, and the writer must not make one
    virtual void stay(Chat &, int /*before*/, const std::vector<int> & /*path*/) {}             // of a tree's rows, which began at place `before`, only this path stays (keep): what the processor has of them moves together
    virtual void gather(Encoder &, Chat &, Span) { fail("this model can't move kept rows together"); }       // behind a check whose rows were a tree, with its Record. Encoder::chat is set. Doesn't wait
    struct Lent { const Layer * start = nullptr, * end = nullptr; const Choice * table = nullptr; std::map<int, Span> * taken = nullptr; Span scratch = {}; };
    virtual Lent lend() { return {}; }              // for the draft alone: the embedding, the output table with its way, where it can say which layers' inputs it wants, and the scratch memory, which is free behind the last step of a piece
    int most = ROWS;                                // rows there is room for: WIDEST or PIECE if every part has a way for so many. CORE_PIECE=N: another number, for a model that can go in sets
    // A piece of more than ROWS rows goes through a part that has no way for so many in sets of at most ROWS, one behind the other inside the same submission. Each set is a small piece of its own, with a Check
    // and lines of its own. Chats that keep states change the place with every set (Check.turn), so the number of sets is odd: then the last one leaves its state where the whole piece would
    virtual bool in_sets() const { return false; }
    bool sets_only = false;                         // for tests: a piece goes in sets through every part (see in_sets), also where a way could take it in one
    const char * but = nullptr;                     // for tests: with sets_only, this one part still takes a piece in one
    void walk();                                    // prepares the kernels of all checks and pieces of prompts that the chosen ways can do
    void list() const;                              // prints the chosen ways
    std::string used(int rows) const;               // their names for a check of so many rows

protected:
    struct Pass {                                   // one submission
        Model & model; Encoder e; int rows = 0, wanted = 0; double began = 0; id<MTLCommandBuffer> buffer = nil; bool silent = false;       // wanted: the last rows whose scores are wanted. silent: not even those, a model may leave out what only they need
        ~Pass();                                    // after an error: an encoder has to be ended before it goes
        void part(const Choice * c, const Layer & l, const Places & p, bool last = false);      // last: only the wanted rows. The places have to begin at them
        void show(const char * name, int layer, Span values, int width);        // only after a part
        void begin(); void commit(); void finish();
        std::vector<const char *> stamped;          // with CORE_PARTS: the parts in order
        void open(const char * name);
        std::function<void(Encoder &)> beside;      // steps that belong to no part, such as zeros in the chats' memory. They go into the next part, beside its first step
        // Before every second layer of a longer piece of a prompt the GPU looks for a stop sign, and leaves out all that follows if it finds one. So a piece stays one submission (a cut costs 3 ms on
        // the M5) and is still over after two layers
        void look();
        int looks = 0;
        Encoder::Gate gate;
        // What the processor brings while the chip already works on the piece. halt: the chip waits here until `later` has run. It runs right behind commit, on the thread that sends
        std::function<void()> later;
        void halt();
        // For two pieces that take turns. pause: sends what is encoded so far, and `tell` gets this value when it is through. resume: what follows begins when `until` has its value, and behind all that was sent before
        // If that submission fails, `tell` jumps to its end, so that nobody waits for a value that never comes. What the others then calculate is lost, and `finish` says so
        void pause(id<MTLSharedEvent> tell, uint64_t value);
        void resume(id<MTLSharedEvent> until = nil, uint64_t value = 0);
        std::vector<id<MTLCommandBuffer>> sent;
        bool lost = false;                          // a test left a value out
    };
    // Writes the numbers of a check or piece into `checks`, which is made if it isn't there, and gets the pass ready for `encode`
    Places number(Pass & pass, id<MTLBuffer> __strong & checks, const std::vector<Part> & parts, int wanted);
    void count(const std::vector<Part> & parts);
    id<MTLSharedEvent> brought = nil;                           // for Pass::halt, and how often a piece has waited there
    uint64_t halts = 0;
    Places rows_behind(Encoder & e, id<MTLBuffer> numbers, int first, int rows);     // the numbers for the draft's steps behind a piece, [1024 bytes][rows of Line]: `first` is the place of its first row in the chat
    virtual void encode(Pass & pass, const std::vector<Part> & parts, const Places & guests) = 0;       // all parts of a check
    bool sets(const Choice * c, int rows) const { return rows > ROWS && in_sets() && (!c->at[rows] || (sets_only && !(but && !strcmp(c->part, but)))); }
    virtual void set(Pass &, const Way &, const Layer &, const Places &, int /*from*/, int /*rows*/, int /*turn*/, int /*tokens*/, Span /*lines*/) {}      // encodes one. The checks are those of the set
    static std::vector<int> sets_of(int rows);
    virtual bool stops() const { return true; }                 // may leave out the rest of a long piece that nobody wants any more. Not with steps whose number of groups another step finds out
    const float * scores() const { return values(score_place()); }
    // A long piece with all units of the chip, if the model has such a way, and from how many tokens on it is the better one behind so many stored ones. It doesn't count them. Null: stopped
    virtual bool can_together() const { return false; }
    virtual int together_from(int /*stored*/) const { return NEVER; }
    virtual const float * read_together(Chat &, const int32_t *, int, int /*scores*/, const Follow &, const Stop &) { return nullptr; }
    void behind(Chat & chat, int first, int rows, const std::map<int, Span> & streams, const Follow & follow);      // sends the draft's steps for these rows of such a piece
    virtual void hold(const std::vector<Part> &, std::vector<id<MTLResource>> &) {}             // buffers that kernels reach through addresses

    void expect(const char * front, const std::map<std::string, double> & values) const;        // the file's keys have to have these values
    void expect(const char * front, const char * key, const std::vector<double> & list) const;  // the same for a list. It may be longer
    void no_more(const std::vector<std::string> & fronts, int layers) const;                       // the file has no more layers than these, and outside of them only weights whose names begin so
    void fill(std::vector<Layer *> layers, Layer & end, const char * last);                     // each layer's list of weights. `last`: front of the names after the layers
    // What fill has found has to be exactly this: kernels read a weight without asking for its size or format, and one that nobody reads would be left out of the answer silently. types: "Q4_K" or
    // "Q8_0,Q5_K". group 0: every layer has it. 1 and 2: every layer has all of one of them and nothing of the other. 3: a layer has all of it or nothing
    struct Weight { const char * name; std::vector<int64_t> ne; const char * types; int group = 0; };
    void agree(const std::vector<Layer *> & layers, const std::vector<Weight> & wanted) const;
    size_t filled = 0;                                          // bytes of all weights that fill has found
    const Choice * choose(const char * part, Layer & layer, const char * other = nullptr);    // before load: it decides the order of the weights. other: the part to take if there is no way for this one
    void load(Layer & layer);
    void settle(std::initializer_list<const Choice *> last);    // after the last choose: sets `most`. `last`: parts that only see the wanted rows
    void plan(std::vector<std::pair<Span *, size_t>> places);   // one buffer for values that go from part to part
    std::map<std::string, std::vector<uint8_t>> raw;            // bytes of the layer that is being loaded. Weights that aren't in the file: put here before choose
    static float * values(const Span & s) { return (float *) ((char *) s.buffer.contents + s.at); }
private:
    std::vector<std::unique_ptr<Choice>> choices;
    id<MTLBuffer> checks = nil;
    int blocks = 0;                                             // layers
    Span signs;                                                 // for Pass::look: [look] a stop sign, each in a line of its own, [look] was it open, [look][wanted, real][LOOK_STEPS][3] of Encoder::Gate
    std::unique_ptr<Pass> going;                                // sent, and nobody has waited for it
    std::vector<Part> reading;                                  // the piece under way
    int guessed = 0;                                            // its last tokens that are guesses
    Follow later;                                               // of a long piece that has not begun
    std::vector<int32_t> tokens;
    void send(const std::vector<Part> & parts, int wanted, const Follow & follow = {}, bool silent = false);
    const float * wait();
    const std::vector<uint8_t> & bytes(const Layer & layer, const std::string & name);
    const File::Place & place(const Layer & layer, const std::string & name) const;
    bool orders_fit(const Way & way, const Layer & layer);
};

// Models by the name of their architecture in the file.
struct Kind { const char * architecture; std::function<std::unique_ptr<Model>(Engine &, const std::string & path, int room, bool exact)> make; };
std::vector<Kind> & kinds();
struct Known { Known(Kind k) { kinds().push_back(std::move(k)); } };
std::unique_ptr<Model> open_model(Engine & engine, const std::string & path, int room, bool exact);

}  // namespace core
