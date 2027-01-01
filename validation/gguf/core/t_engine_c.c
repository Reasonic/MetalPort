/* t_engine_c KERNELS TARGET.gguf DRAFT.gguf PROMPTS [TOKENS]: the engine through engine_c.h alone, in plain C. This program is the store: it owns the blocks.
   DRAFT -: without a draft, one row a round. CORE_MODELS: folder of Core ML models. They load in the background, and the first prompt must not wait for them.
   WAIT=SECONDS: then waits at most so long until they are there, and it is a fault if they are not. Otherwise the rest may be read by either way.
   PROMPTS: a line "name id id ..." for each (t_core_tokens), at least four. Greedy.
   REST=SECONDS,SECONDS,...: no other test, but the same answer again after each of these rests, and with the rest in its middle. With CORE_KEEP=5 and rests of 3 and 8 the weights stay ready
   over one and are given up in the other, as with 180 s in use.
   Strict, token by token: a chat between whose rounds another prompt is read, a stopped piece, and a long chat whose unseen blocks were given back.
   Chats in turns begin anew each time, with other rows, and then a near tie can go the other way. There only the first 8 tokens have to be the same. */
#include "../../../metalport/gguf/core/engine_c.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MOST = 8192, ENTRIES = MOST/256 + 1, ALL = 1 << 30 };
static mp_engine * e;
static mp_info info;
static int bad, taken;
typedef struct {
    uint64_t number;
    int stored, count, over;                    /* count: tokens of the answer. text[stored] is the newest */
    int32_t text[MOST + 1];
    uint64_t table[MP_KINDS][ENTRIES];
    char own[MP_KINDS][ENTRIES];
} Chat;
typedef struct { int count; int32_t ids[MOST]; char name[32]; } Prompt;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double) t.tv_sec*1e3 + (double) t.tv_nsec/1e6; }
static void must(int result, const char * what) { if (result != MP_OK) { printf("%s: %s\n", what, mp_error(e)); exit(1); } }
static void refused(int result, const char * what) { if (result == MP_OK) bad = 1; printf("  %-42s %s\n", what, result == MP_OK ? "NOT REFUSED" : mp_error(e)); }
static void check(int good, const char * what) { if (!good) bad = 1; printf("%s: %s\n", what, good ? "yes" : "NO"); }

static Chat * chat(void) { static uint64_t number; Chat * c = calloc(1, sizeof(Chat)); c->number = ++number; return c; }
static void take(Chat * c, int k, int i) {
    mp_piece p;
    must(mp_take(e, info.bytes[k]*(uint64_t) info.block, &p), "a block");
    c->table[k][i] = p.place; c->own[k][i] = 1; ++taken;
}
static void drop(Chat * c, int k, int i) {
    const mp_piece p = {0, c->table[k][i]};
    if (c->own[k][i]) { must(mp_give(e, &p), "giving a block back"); --taken; }
    c->table[k][i] = 0; c->own[k][i] = 0;
}
static void room(Chat * c, int upto) { for (int k = 0; k < info.kinds; ++k) for (int i = c->stored/info.block; i*info.block < upto; ++i) if (!c->table[k][i]) take(c, k, i); }
static void leave(Chat * c) { for (int k = 0; k < info.kinds; ++k) for (int i = 0; i < ENTRIES; ++i) drop(c, k, i); free(c); }
static int tidy(Chat * c) {                     /* gives back the blocks that no row sees any more */
    int gone = 0;
    for (int k = 0; k < info.kinds; ++k) for (int i = 0; info.window[k] && (i + 1)*info.block <= c->stored - info.window[k] + 1; ++i) if (c->table[k][i]) { drop(c, k, i); ++gone; }
    return gone;
}
static mp_part part(const Chat * c, int left) {
    mp_part p;
    memset(&p, 0, sizeof(p));
    p.chat = c->number; p.stored = c->stored; p.entries = ENTRIES; p.text = c->text; p.token = c->text[c->stored]; p.left = left;
    for (int k = 0; k < info.kinds; ++k) p.table[k] = c->table[k];
    p.choice.top_p = 1; p.choice.ends[0] = 200001; p.choice.ends[1] = 200008; p.choice.ends_count = 2;
    return p;
}
/* One piece of a prompt. 1: it was the last, and the first token of the answer is there */
static int read_piece(Chat * c, const Prompt * p, const mp_copy * copies, int copied) {
    const int left = p->count - c->stored, n = mp_cut(e, c->stored, left, 0), more = left - n;
    room(c, c->stored + n);
    const mp_part a = part(c, 1);
    mp_result r;
    must(mp_read(e, &a, p->ids + c->stored, n, more, !more, 0, copies, copied), "a piece");
    must(mp_wait(e, NULL, NULL, &r), "waiting for a piece");
    memcpy(c->text + c->stored, p->ids + c->stored, (size_t) n*4);
    c->stored += n;
    if (more) return 0;
    if (r.part[0].count != 1) { printf("no first token\n"); exit(1); }
    c->text[c->stored] = r.part[0].tokens[0]; c->count = 1;
    return 1;
}
static void read_all(Chat * c, const Prompt * p) { while (!read_piece(c, p, NULL, 0)) {} }
/* A whole prompt, and behind its last piece a guessed beginning of the answer. Gives what came true and the token behind it */
static mp_gain read_guessed(Chat * c, const Prompt * p, const int32_t * guess, int guesses, int left, double temperature) {
    static int32_t ids[MOST];
    for (int n; (n = mp_cut(e, c->stored, p->count - c->stored + guesses, guesses)) < p->count - c->stored + guesses;) {
        room(c, c->stored + n);
        const mp_part a = part(c, 1);
        mp_result r;
        must(mp_read(e, &a, p->ids + c->stored, n, p->count - c->stored - n, 0, 0, NULL, 0), "a piece");
        must(mp_wait(e, NULL, NULL, &r), "waiting for a piece");
        memcpy(c->text + c->stored, p->ids + c->stored, (size_t) n*4);
        c->stored += n;
    }
    const int n = p->count - c->stored;
    memcpy(ids, p->ids + c->stored, (size_t) n*4);
    if (guesses) memcpy(ids + n, guess, (size_t) guesses*4);
    room(c, c->stored + n + guesses);
    mp_part a = part(c, left);
    a.choice.temperature = temperature; a.choice.seed = 7;
    mp_result r;
    must(mp_read(e, &a, ids, n + guesses, 0, 1, guesses, NULL, 0), "a piece with guesses");
    must(mp_wait(e, NULL, NULL, &r), "waiting for a piece with guesses");
    const mp_gain g = r.part[0];
    if (g.count < 1) { printf("no first token\n"); exit(1); }
    memcpy(c->text + c->stored, ids, (size_t) n*4);
    memcpy(c->text + c->stored + n, g.tokens, (size_t) g.count*4);
    c->stored += n + g.count - 1; c->count = g.count; c->over = g.over;
    return g;
}
/* Rounds until all have `want` tokens, or so many rounds. Returns how many there were */
static int go_on(Chat ** list, int chats, int want, int rounds) {
    int sent = 0, got = 0, more = 1;
    while (1) {
        while (more && sent - got < info.ahead && sent < rounds) {
            mp_part parts[MP_CHATS];
            for (int i = 0; i < chats; ++i) {
                room(list[i], list[i]->stored + info.rows*(sent - got + 1));
                parts[i] = part(list[i], want - list[i]->count);
            }
            must(mp_round(e, parts, chats, NULL, 0), "a round");
            ++sent;
        }
        if (sent == got) return got;
        mp_result r;
        must(mp_wait(e, NULL, NULL, &r), "waiting for a round");
        ++got;
        more = 0;
        for (int i = 0; i < chats; ++i) {
            Chat * c = list[i];
            memcpy(c->text + c->stored + 1, r.part[i].tokens, (size_t) r.part[i].count*4);
            c->stored += r.part[i].count; c->count += r.part[i].count; c->over = r.part[i].over;
            more |= !c->over;
            if (r.part[i].rows < r.part[i].count || r.part[i].rows > info.rows) { printf("%d tokens out of %d rows\n", r.part[i].count, r.part[i].rows); bad = 1; }
        }
    }
}
static Chat * written(const Prompt * p, int want, int say) {
    Chat * c = chat();
    const double a = now();
    read_all(c, p);
    const double b = now();
    const int rounds = go_on(&c, 1, want, ALL);
    const double ms = now() - b;
    if (say) printf("%-8s prompt %4d in %5.0f ms, %3d tokens in %2d rounds: %.1f ms a round, %.1f tokens/s\n", p->name, p->count, b - a, c->count, rounds, ms/rounds, (c->count - 1)/ms*1e3);
    return c;
}
/* Tokens of two answers to the same prompt that are alike, from the first on */
static int same(const Chat * a, const Chat * b) {
    const int from = a->stored + 1 - a->count, most = a->count < b->count ? a->count : b->count;
    int n = 0;
    while (n < most && a->text[from + n] == b->text[from + n]) ++n;
    return n;
}
static int alike(const Chat * a, const Chat * b) { return a->count == b->count && same(a, b) == a->count; }
static int soon(void * asked) { return ++*(int *) asked > 3; }

/* STOPS=N: no other test, but how long a prompt's piece takes, N times, and how long after the store said "stop" the engine is free again. The wish comes at N places over the piece's time.
   Pieces of 48, 128 and 256 tokens and the largest. Over 200 ms is a fault. WAIT: first waits at most so many seconds for the Neural Engine. CORE_GATE=0: no stop signs for the chip, and no gate for empty rounds */
static double due, wished;
static int from_then(void * self) { (void) self; const double t = now(); if (t < due) return 0; if (!wished) wished = t; return 1; }
static void stops(const Prompt * prompts, int known, int repeats) {
    static Prompt all;
    const int enough = info.context - 1;
    for (int i = 0; all.count < enough; i = (i + 1)%known) for (int t = 0; t < prompts[i].count && all.count < enough; ++t) all.ids[all.count++] = prompts[i].ids[t];
    const int first = info.piece, most = getenv("WAIT") ? atoi(getenv("WAIT")) : 0;
    const double came = now();
    while (info.piece == first && first <= 256 && now() - came < most*1e3) { nanosleep(&(struct timespec) {0, 50000000}, NULL); mp_about(e, &info); }
    if (most) check(info.piece > 256, "the Neural Engine is ready");
    const int largest = mp_cut(e, 0, all.count, 0), counts[4] = {48, 128, 256, largest};
    Chat * c = chat();
    room(c, largest < 256 ? 256 : largest);
    for (int k = 0; k < (largest > 256 ? 4 : 3); ++k) {
        mp_result r;
        double whole = 0, high = 0, sum = 0;
        int early = 0;
        printf("%4d tokens:", counts[k]);
        for (int i = 0; i <= repeats; ++i) {            /* the first one doesn't count */
            const mp_part p = part(c, 1);
            const double began = now();
            must(mp_read(e, &p, all.ids, counts[k], 0, 1, 0, NULL, 0), "a piece");
            must(mp_wait(e, NULL, NULL, &r), "waiting for a piece");
            const double ms = now() - began;
            if (i) { printf(" %.1f", ms); whole = whole && whole < ms ? whole : ms; }
            fflush(stdout);
        }
        printf(" ms, the fastest %.1f. Free again after", whole);
        for (int i = 0; i < repeats; ++i) {
            const mp_part p = part(c, 1);
            wished = 0; due = now() + whole*(i + 0.5)/repeats;
            must(mp_read(e, &p, all.ids, counts[k], 0, 1, 0, NULL, 0), "a piece to stop");
            must(mp_wait(e, from_then, NULL, &r), "stopping");
            if (!r.stopped) { ++early; continue; }
            const double ms = now() - wished;
            printf(" %.0f", ms); sum += ms; high = high > ms ? high : ms;
            fflush(stdout);
        }
        printf(" ms, at most %.0f, mean %.0f. %d were done before\n", high, early < repeats ? sum/(repeats - early) : 0, early);
        if (high > 200) bad = 1;
    }
    leave(c);
    /* an answer of one token, and a second round was already sent: that one has nothing to do */
    double first_ms = 0, second = 0, whole = 0;
    for (int i = 0; i <= repeats; ++i) {
        mp_result r[2];
        c = chat();
        read_all(c, &prompts[0]);
        for (int k = 0; k < 2; ++k) { room(c, c->stored + info.rows*(k + 1)); const mp_part p = part(c, 1); must(mp_round(e, &p, 1, NULL, 0), "a round"); }
        for (int k = 0; k < 2; ++k) must(mp_wait(e, NULL, NULL, &r[k]), "waiting for a round");
        if (r[0].part[0].over != MP_LIMIT || r[1].part[0].over != MP_LIMIT || r[0].part[0].count != 1 || r[1].part[0].count) { printf("an answer of one token did not end with it\n"); bad = 1; }
        if (i) { first_ms += r[0].ms/repeats; second += r[1].ms/repeats; }
        leave(c);
    }
    printf("an answer of one token: its round %.1f ms, the empty one behind it %.1f\n", first_ms, second);
    printf("20 rounds that all have work:");              /* none of them comes behind the end of the answer */
    for (int i = 0; i <= repeats; ++i) {
        c = chat();
        read_all(c, &prompts[0]);
        whole = now();
        const int rounds = go_on(&c, 1, 512, 20);
        if (i) printf(" %.2f", (now() - whole)/rounds);
        if (c->over) printf(" (the answer ended)");
        leave(c);
    }
    printf(" ms a round\n");
    if (second > first_ms/4 && !(getenv("CORE_GATE") && !atoi(getenv("CORE_GATE")))) bad = 1;
    printf(bad ? "FAILED\n" : "good\n");
}

/* FIRST=N: no test, but the time from a prompt to the first token that a reader sees, N times for each prompt, in a new chat each time. Once read in full, once with the beginning that all
   prompts share already stored (the system's text). The header of the answer before goes behind the prompt as a guess, and a round follows if no visible token came with the prompt. */
static int seen(const Chat * c, int * header) {         /* the first visible token of the answer, or -1. 200022 begins a header, 200023 ends it, and a prompt ends inside one */
    int inside = 1;
    for (int i = c->stored + 1 - c->count; i <= c->stored; ++i) {
        const int t = c->text[i];
        if (t == 200022) inside = 1; else if (t == 200023) inside = 0; else if (t < 200000 && !inside) { *header = i - (c->stored + 1 - c->count); return t; }
    }
    return -1;
}
static void first_text(const Prompt * prompts, int known, int repeats) {
    int kept = 0, guesses = 0, header = 0;
    int32_t guess[MP_ROWS];
    for (int same = 1; same; ) { for (int i = 1; i < known; ++i) same &= kept + 1 < prompts[i].count && prompts[i].ids[kept] == prompts[0].ids[kept]; same &= kept + 1 < prompts[0].count; kept += same; }
    printf("all %d prompts begin with the same %d tokens\n", known, kept);
    for (int warm = 1; warm >= 0; --warm) for (int i = 0; i < (warm ? 1 : known); ++i) {
        double ms[2][64]; int token = -1, rounds = 0;
        for (int r = 0; r < (warm ? 4 : repeats) && r < 32; ++r) for (int half = 0; half < 2; ++half) {
            Chat * c = chat();
            if (half && kept) { Prompt head = prompts[i]; head.count = kept; while (c->stored < kept) { const int n = mp_cut(e, c->stored, kept - c->stored, 0); room(c, c->stored + n); const mp_part a = part(c, 1); mp_result x;
                must(mp_read(e, &a, head.ids + c->stored, n, 1, 0, 0, NULL, 0), "the beginning"); must(mp_wait(e, NULL, NULL, &x), "waiting for the beginning"); memcpy(c->text + c->stored, head.ids + c->stored, (size_t) n*4); c->stored += n; } }
            const double began = now();
            read_guessed(c, &prompts[i], guess, guesses, 64, 0);
            while ((token = seen(c, &header)) < 0 && !c->over) { go_on(&c, 1, 64, 1); ++rounds; }
            ms[half][r] = now() - began;
            if (token >= 0 && header < MP_ROWS) { guesses = header; memcpy(guess, c->text + c->stored + 1 - c->count, (size_t) guesses*4); }
            leave(c);
        }
        if (warm) { printf("the answer's header:"); for (int k = 0; k < guesses; ++k) printf(" %d", guess[k]); printf("\n"); continue; }
        for (int half = 0; half < 2; ++half) {
            double * v = ms[half];
            for (int x = 1; x < repeats; ++x) for (int y = x; y && v[y] < v[y - 1]; --y) { const double z = v[y]; v[y] = v[y - 1]; v[y - 1] = z; }
            printf("%-10s %4d tokens%s: first visible text after %.1f ms (%.1f to %.1f), token %d, %.1f rounds\n", prompts[i].name, half ? prompts[i].count - kept : prompts[i].count, half ? " behind a kept beginning" : ", read in full       ", v[repeats/2], v[0], v[repeats - 1], token, rounds/2.0/repeats);
        }
    }
}
static void rest(double seconds) { nanosleep(&(struct timespec) {(time_t) seconds, (long) ((seconds - (double) (time_t) seconds)*1e9)}, NULL); }
static void rests(const Prompt * p, const char * list) {
    Chat * first = written(p, 64, 1);
    leave(written(p, 64, 1));
    for (const char * at = list; *at; at += strcspn(at, ","), at += *at == ',') {
        const double seconds = atof(at);
        if (seconds <= 0 || seconds > 400) { printf("REST=%s is no list of seconds\n", list); bad = 1; break; }
        rest(seconds);
        printf("after %.1f s: ", seconds);
        Chat * c = written(p, 64, 1);
        check(alike(first, c), "  the same answer");
        leave(c);
        c = chat();
        read_all(c, p);
        go_on(&c, 1, 64, 4);
        const int before = c->count;
        rest(seconds);
        go_on(&c, 1, 64, ALL);
        printf("  %.1f s of rest behind %d tokens of %d", seconds, before, c->count);
        check(alike(first, c), ", the same answer");
        leave(c);
    }
    leave(first);
    printf(bad ? "FAILED\n" : "good\n");
}
int main(int argc, char ** argv) {
    static Prompt prompts[16], all;
    static char line[1 << 20];
    char error[256] = "";
    int known = 0;
    if (argc < 5) { printf("usage: KERNELS TARGET DRAFT PROMPTS [TOKENS]\n"); return 2; }
    const int want = argc > 5 ? atoi(argv[5]) : 96;
    setvbuf(stdout, NULL, _IOLBF, 0);
    FILE * f = fopen(argv[4], "r");
    while (f && known < 16 && fgets(line, sizeof(line), f)) {
        char * t = strtok(line, " \n");
        if (!t) continue;
        Prompt * p = &prompts[known++];
        snprintf(p->name, sizeof(p->name), "%s", t);
        while ((t = strtok(NULL, " \n")) && p->count < MOST) p->ids[p->count++] = atoi(t);
    }
    if (f) fclose(f);
    if (known < 4) { printf("fewer than four prompts\n"); return 2; }

    check(!mp_open(argv[1], "/nothing.gguf", argv[3], NULL, 4096, error, sizeof(error)) && error[0], "a missing model is only an error");
    const double began = now();
    e = mp_open(argv[1], argv[2], strcmp(argv[3], "-") ? argv[3] : NULL, getenv("CORE_MODELS"), 4096, error, sizeof(error));
    if (!e) { printf("%s\n", error); return 1; }
    mp_about(e, &info);
    printf("%s, opened in %.1f s: %d words, %d tokens a chat, pieces of %d, %d rows, blocks of %d tokens:", info.architecture, (now() - began)/1e3, info.vocab, info.context, info.piece, info.rows, info.block);
    for (int k = 0; k < info.kinds; ++k) printf(" %.1f MB (window %d)", (double) (info.bytes[k]*(uint64_t) info.block)/1e6, info.window[k]);
    printf("\n");
    if (info.context > MOST) return 1;

    if (getenv("STOPS")) { const int n = atoi(getenv("STOPS")); stops(prompts, known, n < 1 ? 1 : n > 32 ? 32 : n); mp_close(e); return bad; }
    if (getenv("REST")) { rests(&prompts[0], getenv("REST")); mp_close(e); return bad; }
    if (getenv("FIRST")) { const int n = atoi(getenv("FIRST")); first_text(prompts, known, n < 1 ? 1 : n > 32 ? 32 : n); mp_close(e); return 0; }
    {
        Chat * c = written(&prompts[0], 16, 0);  /* pipelines */
        const double a = now();
        leave(c);
        leave(written(&prompts[1], 16, 1));
        mp_about(e, &info);
        printf("%.1f s after opening, pieces of %d\n", (now() - began)/1e3, info.piece);
        const int first = info.piece, most = getenv("WAIT") ? atoi(getenv("WAIT")) : 0;
        while (info.piece == first && first <= 256 && now() - a < most*1e3) { nanosleep(&(struct timespec) {0, 50000000}, NULL); mp_about(e, &info); }
        if (most) { printf("%.1f s after opening, pieces of %d. ", (now() - began)/1e3, info.piece); check(info.piece > 256, "the Neural Engine is ready"); }
    }
    Chat * a = written(&prompts[0], want, 1), * b = written(&prompts[1], want, 1);

    {   /* going back and reading as many other tokens: the next round may not take the chat for the one it left. And a round too many, which may not stop the engine */
        Chat * c = chat(), * fresh = chat();
        mp_result r;
        const Prompt * p = &prompts[1];
        read_all(c, p);
        go_on(&c, 1, 64, 4);
        check(!c->over && c->count > 3, "after four rounds the answer goes on");
        const int end = c->stored, to = c->count + 24;
        memcpy(c->text + end - 3, prompts[2].ids + 5, 3*4);
        c->stored = end - 3;
        mp_part a = part(c, 1);
        must(mp_read(e, &a, c->text + c->stored, 3, 0, 1, 0, NULL, 0), "three other tokens");
        must(mp_wait(e, NULL, NULL, &r), "waiting for them");
        c->stored = end; c->text[end] = r.part[0].tokens[0];
        go_on(&c, 1, to, ALL);
        read_all(fresh, p);
        for (int n; fresh->stored < end; fresh->stored += n) {
            n = end - fresh->stored < 16 ? end - fresh->stored : 16;
            room(fresh, fresh->stored + n);
            memcpy(fresh->text + fresh->stored, c->text + fresh->stored, (size_t) n*4);
            a = part(fresh, 1);
            must(mp_read(e, &a, fresh->text + fresh->stored, n, end - fresh->stored - n, fresh->stored + n == end, 0, NULL, 0), "a short piece");
            must(mp_wait(e, NULL, NULL, &r), "waiting for a short piece");
        }
        fresh->text[end] = r.part[0].tokens[0]; fresh->count = to - 24;
        go_on(&fresh, 1, to, ALL);
        check(alike(c, fresh), "went back and read as many other tokens: the same answer as with these tokens from the start");
        leave(fresh); leave(c);
        c = chat();
        read_all(c, p);
        room(c, c->stored + 64);
        for (int k = 0; k < 2; ++k) { a = part(c, 1); must(mp_round(e, &a, 1, NULL, 0), "a round"); }
        must(mp_wait(e, NULL, NULL, &r), "waiting for a round");
        c->text[c->stored + 1] = r.part[0].tokens[0]; ++c->stored; ++c->count;
        a = part(c, 8);
        refused(mp_round(e, &a, 1, NULL, 0), "a round behind the end of all answers");
        must(mp_wait(e, NULL, NULL, &r), "waiting for the empty round");
        go_on(&c, 1, want, ALL);
        check(alike(c, b), "the same answer after that");
        leave(c);
    }
    {   /* guessed beginnings of the answer behind the prompt: all right, wrong at once, wrong in the middle. Then the same answer as without */
        const int32_t * right = a->text + a->stored + 1 - a->count;
        int32_t guess[4];
        for (int wrong = 4; wrong >= 0; wrong -= 2) {
            Chat * c = chat();
            memcpy(guess, right, sizeof(guess));
            if (wrong < 4) guess[wrong] = guess[wrong] == 11 ? 12 : 11;
            const double began = now();
            const mp_gain g = read_guessed(c, &prompts[0], guess, 4, want, 0);
            const double ms = now() - began;
            go_on(&c, 1, want, ALL);
            printf("4 guesses behind the prompt, %s: %d tokens out of %d rows after %.0f ms. ", wrong == 4 ? "all right" : wrong ? "the third wrong" : "the first wrong", g.count, g.rows, ms);
            printf("The first %d of %d tokens are the same. ", same(a, c), a->count);
            check(g.count == (wrong == 4 ? 5 : wrong + 1) && g.rows == 5 && same(a, c) >= 8, "As they should be");
            leave(c);
        }
        Chat * c = chat();
        memcpy(guess, right, sizeof(guess));
        mp_gain g = read_guessed(c, &prompts[0], guess, 4, 2, 0);
        check(g.count == 2 && g.over == MP_LIMIT, "an answer of two tokens ends inside the guesses");
        leave(c);
        /* the time to the token behind four guesses: in the piece, or in a round behind it. In turns */
        for (int turn = 0; turn < 3; ++turn) for (int with = 0; with < 2; ++with) {
            c = chat();
            const double began = now();
            read_guessed(c, &prompts[0], guess, with ? 4 : 0, want, 0);
            const double first = now() - began;
            while (c->count < 5) go_on(&c, 1, want, 1);
            printf("%s%.0f ms to the first token, %.0f to the fifth", with ? "; with guesses " : turn ? "\n" : "", first, now() - began);
            leave(c);
        }
        printf("\n");
        /* with a temperature: the same noise at the same place, so right guesses change nothing */
        Chat * d = chat();
        read_guessed(d, &prompts[0], NULL, 0, want, 0.7);
        int32_t warm[4];
        int n = 0;
        for (; n < 4; ++n) {                    /* one token after the other, each from a prompt that has those before it */
            static Prompt longer;
            longer = prompts[0];
            memcpy(longer.ids + longer.count, warm, (size_t) n*4); longer.count += n;
            Chat * x = chat();
            warm[n] = read_guessed(x, &longer, NULL, 0, want, 0.7).tokens[0];
            leave(x);
        }
        c = chat();
        double began = now();
        g = read_guessed(c, &prompts[0], warm, 4, want, 0.7);
        printf("temperature 0.7: %d of 5 tokens out of the guesses, %.0f ms. ", g.count, now() - began);
        check(g.count >= 4 && d->text[d->stored] == g.tokens[0], "As one after the other");
        leave(c); leave(d);
    }
    printf("wrong requests:\n");
    {
        Chat * c = chat();
        mp_result r;
        const mp_piece none = {0, 12345};
        mp_part p = part(c, 1);
        const mp_copy odd = {a->table[0][0], a->table[1][0]};
        const int32_t wrong[2] = {5, info.vocab};
        refused(mp_wait(e, NULL, NULL, &r), "waiting for nothing");
        refused(mp_give(e, &none), "giving back what was never taken");
        refused(mp_read(e, &p, prompts[2].ids, 5, 0, 1, 0, NULL, 0), "no memory");
        room(c, 16);
        p = part(c, 1);
        mp_about(e, &info);
        refused(mp_read(e, &p, prompts[2].ids, info.piece + 1, 0, 1, 0, NULL, 0), "too long a piece");
        refused(mp_read(e, &p, wrong, 2, 0, 1, 0, NULL, 0), "a token that doesn't exist");
        refused(mp_read(e, &p, prompts[2].ids, 5, 0, 1, 0, &odd, 1), "a copy between two sizes");
        refused(mp_read(e, &p, prompts[2].ids, 5, 0, 1, 5, NULL, 0), "nothing but guesses");
        refused(mp_read(e, &p, prompts[2].ids, 5, 7, 0, 2, NULL, 0), "guesses in the middle of a prompt");
        p = part(a, 0);
        refused(mp_round(e, &p, 1, NULL, 0), "an answer without room for a token");
        const mp_part two[2] = {part(a, 9), part(a, 9)};
        refused(mp_round(e, two, 2, NULL, 0), "the same chat twice");
        p = part(a, 9); p.stored = info.context - 1;
        refused(mp_round(e, &p, 1, NULL, 0), "no room in the chat");
        leave(c);
    }
    {   /* a piece that nobody wants any more, then the same again */
        Chat * c = chat();
        int asked = 0;
        mp_result r;
        room(c, 16);
        const mp_part p = part(c, 1);
        must(mp_read(e, &p, prompts[0].ids, 16, 0, 0, 0, NULL, 0), "a piece to stop");
        must(mp_wait(e, soon, &asked, &r), "stopping");
        printf("a piece was stopped after %.1f ms: %s\n", r.ms, r.stopped ? "yes" : "no, it was done before");
        read_all(c, &prompts[0]);
        go_on(&c, 1, want, ALL);
        check(alike(a, c), "after it the same answer");
        leave(c);
    }
    {
        Chat * c = chat(), * d = chat();
        int done = 0, between = 0;
        read_all(c, &prompts[0]);
        while (!c->over) { go_on(&c, 1, want, 2); if (!done) { done = read_piece(d, &prompts[2], NULL, 0); ++between; } }
        printf("%d pieces of another prompt were read between its rounds. ", between);
        check(alike(a, c), "The same answer");
        leave(c); leave(d);
    }
    {   /* a chat that begins like another: whole blocks are shared, the one it will write into is copied in front of its first piece */
        Chat * c = chat(), * d = chat();
        mp_copy copies[MP_KINDS];
        read_all(c, &prompts[0]);
        d->stored = c->stored - 1;
        memcpy(d->text, c->text, sizeof(c->text));
        const int i = d->stored/info.block;
        for (int k = 0; k < info.kinds; ++k) {
            memcpy(d->table[k], c->table[k], (size_t) i*8);
            take(d, k, i);
            copies[k].from = c->table[k][i]; copies[k].to = d->table[k][i];
        }
        read_piece(d, &prompts[0], copies, info.kinds);
        go_on(&d, 1, want, ALL);
        printf("from a shared beginning: the first %d of %d tokens are the same (its last prompt token was read alone)\n", same(a, d), a->count);
        if (same(a, d) < 8) bad = 1;
        go_on(&c, 1, want, ALL);
        check(alike(a, c), "the chat it began with isn't changed by it");
        leave(d); leave(c);
    }
    {
        Chat * c[2] = {chat(), chat()}, * d[2] = {chat(), chat()};
        for (int i = 0; i < 2; ++i) { read_all(c[i], &prompts[i]); read_all(d[i], &prompts[i]); }
        double t = now();
        while (!c[0]->over || !c[1]->over) for (int i = 0; i < 2; ++i) if (!c[i]->over) go_on(&c[i], 1, want, 3);
        double ms = now() - t;
        printf("in turns, three rounds each: %.1f tokens/s together, the first %d of %d and %d of %d tokens as alone\n", (c[0]->count + c[1]->count - 2)/ms*1e3, same(a, c[0]), a->count, same(b, c[1]), b->count);
        t = now();
        go_on(d, 2, want, ALL);
        ms = now() - t;
        printf("both in each round: %.1f tokens/s together, the first %d of %d and %d of %d tokens as alone\n", (d[0]->count + d[1]->count - 2)/ms*1e3, same(a, d[0]), a->count, same(b, d[1]), b->count);
        for (int i = 0; i < 2; ++i) { if (same(i ? b : a, c[i]) < 8 || same(i ? b : a, d[i]) < 8) bad = 1; leave(c[i]); leave(d[i]); }
    }
    {   /* longer than the window */
        int gone = 0;
        snprintf(all.name, sizeof(all.name), "long");
        for (int i = 0; all.count < 2600; i = (i + 1)%known) for (int t = 0; t < prompts[i].count && all.count < 2600; ++t) all.ids[all.count++] = prompts[i].ids[t];
        Chat * c = written(&all, want, 1), * d = chat();
        while (!read_piece(d, &all, NULL, 0)) gone += tidy(d);
        while (!d->over) { gone += tidy(d); go_on(&d, 1, want, 4); }
        printf("%d blocks that no row sees were given back on the way. ", gone);
        check(gone > 0 && alike(c, d), "The same long answer");
        leave(c); leave(d);
    }
    leave(a); leave(b);
    check(taken == 0, "all blocks are back");
    mp_close(e);
    printf(bad ? "FAILED\n" : "good\n");
    return bad;
}
