/* t_engine_state KERNELS TARGET.gguf DRAFT.gguf PROMPTS [TOKENS]: chats with a state of a fixed size (Qwen4) through engine_c.h alone, in plain C. This program is the store: it owns blocks and states.
   PROMPTS: a line "name id id ..." for each, at least four. Greedy, and no token ends an answer.
   Strict, word for word: Qwen4's checks give the same bits for any number of rows, so an answer may not depend on what happened around it. Each answer has to be the one that the same chat writes alone:
   in turns with another chat, several at once, on a state that another chat has used, on blocks, states and copies that are full of other values, from a copy, after a second question, after going back
   inside the last round, and after going back and reading just as many other tokens.
   And what can't be right has to be refused, without changing anything.
   LEFTOVERS=1: no other test, but whether a chat's answers depend on what another chat left in its blocks, for a model without states (Muse) too. CORE_MODELS=FOLDER and WAIT=SECONDS: with all units of the
   chip, as in t_engine_c.c.
   FAULTS=1: no other test, but what happens if the chip or the disk fails (CORE_FAULT, see engine.h). The call has to say so, every later one has to fail too, and nothing may wait forever. */
#include "../../../metalport/gguf/core/engine_c.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MOST = 2048, ENTRIES = MOST/256 + 1, ALL = 1 << 30, LONG = 704 };       /* LONG: also half of it is a multiple of 32, so the same rows are neighbours in every division, and the bits are equal */
static mp_engine * e;
static mp_info info;
static int bad, want = 64, most = ALL, full;    /* most: tokens in a piece of a prompt, if the engine would take more. full: new blocks are filled with 85.3, as if another chat had left that there */
typedef struct { uint64_t number; int stored, count; int32_t text[MOST + 1]; uint64_t table[MP_KINDS][ENTRIES]; void * at[MP_KINDS][ENTRIES]; mp_piece state; } Chat;     /* text[stored] is the newest token, count: tokens of the answer */
typedef struct { int count; int32_t ids[MOST]; char name[32]; } Prompt;
static Prompt prompts[8];

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double) t.tv_sec*1e3 + (double) t.tv_nsec/1e6; }
static void must(int result, const char * what) { if (result != MP_OK) { printf("%s: %s\n", what, mp_error(e)); exit(1); } }
static void refused(int result, const char * what) { if (result == MP_OK) bad = 1; printf("  %-46s %s\n", what, result == MP_OK ? "NOT REFUSED" : mp_error(e)); }
static void check(int good, const char * what) { if (!good) bad = 1; printf("%s: %s\n", what, good ? "yes" : "NO"); }
static mp_piece take(uint64_t bytes) { mp_piece p; must(mp_take(e, bytes, &p), "memory"); return p; }

static Chat * chat_on(mp_piece state) { static uint64_t number; Chat * c = calloc(1, sizeof(Chat)); c->number = ++number; c->state = state; return c; }
static Chat * chat(void) { return chat_on(info.state ? take(info.state) : (mp_piece) {0, 0}); }
static mp_piece pool[MP_KINDS][4*ENTRIES];      /* LEFTOVERS: blocks that a chat has left, for the next one. Nobody empties them */
static int lends, pooled[MP_KINDS];
static mp_piece leave(Chat * c, int keep_state) {               /* gives its memory back. The state can stay for another chat */
    const mp_piece state = c->state;
    for (int k = 0; k < info.kinds; ++k) for (int i = 0; i < ENTRIES; ++i) if (c->table[k][i]) {
        const mp_piece p = {c->at[k][i], c->table[k][i]};
        if (lends && pooled[k] < 4*ENTRIES) pool[k][pooled[k]++] = p; else must(mp_give(e, &p), "giving a block back");
    }
    if (!keep_state && info.state) must(mp_give(e, &state), "giving a state back");
    free(c);
    return state;
}
static void room(Chat * c, int upto) {
    for (int k = 0; k < info.kinds; ++k) for (int i = 0; i*info.block < upto; ++i) if (!c->table[k][i]) {
        const uint64_t bytes = info.bytes[k]*(uint64_t) info.block;
        const mp_piece p = lends && pooled[k] ? pool[k][--pooled[k]] : take(bytes);
        if (full) memset(p.at, 0x55, bytes);
        c->table[k][i] = p.place; c->at[k][i] = p.at;
    }
}
/* A state or a copy of one that was used before: all behind the engine's own notes in front of it */
static void fill(mp_piece p, uint64_t bytes) { const uint64_t place = info.state - info.saved, notes = info.saved - place; memset((char *) p.at + notes, 0x55, bytes - notes); }
static mp_part part(const Chat * c, int left) {
    mp_part p;
    memset(&p, 0, sizeof(p));
    p.chat = c->number; p.stored = c->stored; p.entries = ENTRIES; p.text = c->text; p.token = c->text[c->stored]; p.left = left; p.state = c->state.place; p.choice.top_p = 1;
    for (int k = 0; k < info.kinds; ++k) p.table[k] = c->table[k];
    return p;
}
static int none, on_purpose;                    /* none: a prompt got no first token, as its scores were no numbers. Only a control may see that */
/* Reads these tokens behind the chat, with the answer's first token */
static double read_all(Chat * c, const int32_t * ids, int count) {
    const double began = now();
    memcpy(c->text + c->stored, ids, (size_t) count*4);
    must(mp_soon(e, c->text, c->stored, c->stored + count), "tokens that come soon");
    for (int left = count; left;) {
        const int cut = mp_cut(e, c->stored, left, 0), n = cut < most ? cut : most;
        room(c, c->stored + n);
        const mp_part p = part(c, 1);
        mp_result r;
        must(mp_read(e, &p, c->text + c->stored, n, left - n, left == n, 0, NULL, 0), "a piece");
        must(mp_wait(e, NULL, NULL, &r), "waiting for a piece");
        c->stored += n; left -= n;
        if (!left) { if (r.part[0].count != 1) { none = 1; if (!on_purpose) { printf("no first token\n"); exit(1); } return now() - began; } c->text[c->stored] = r.part[0].tokens[0]; c->count = 1; }
    }
    return now() - began;
}
/* These tokens behind the chat in pieces of at most `each`, and the next token. Up to 16 they have the same bits as in rounds */
static void read_on(Chat * c, const int32_t * ids, int count, int each) {
    while (count) {
        const int n = count < each ? count : each;
        memcpy(c->text + c->stored, ids, (size_t) n*4);
        room(c, c->stored + n);
        const mp_part p = part(c, 1);
        mp_result r;
        must(mp_read(e, &p, c->text + c->stored, n, count - n, n == count, 0, NULL, 0), "a short piece");
        must(mp_wait(e, NULL, NULL, &r), "waiting for a short piece");
        c->stored += n; ids += n; count -= n;
        if (!count) c->text[c->stored] = r.part[0].tokens[0];
    }
}
/* A second question behind the answer, whose last token isn't in memory yet */
static void ask_more(Chat * c, const Prompt * p) {
    static int32_t ids[MOST];
    ids[0] = c->text[c->stored];
    memcpy(ids + 1, p->ids, (size_t) p->count*4);
    read_all(c, ids, p->count + 1);
}
/* Rounds until all have so many tokens, or so many rounds. The copies go with the first one */
static int go_on(Chat ** list, int chats, int tokens, int rounds, const mp_copy * copies, int copied) {
    int sent = 0, got = 0, more = 1;
    while (1) {
        while (more && sent - got < info.ahead && sent < rounds) {
            mp_part parts[MP_CHATS];
            for (int i = 0; i < chats; ++i) { room(list[i], list[i]->stored + info.rows*(sent - got + 1)); parts[i] = part(list[i], tokens - list[i]->count); }
            must(mp_round(e, parts, chats, copies, sent ? 0 : copied), "a round");
            ++sent;
        }
        if (sent == got) return got;
        mp_result r;
        must(mp_wait(e, NULL, NULL, &r), "waiting for a round");
        ++got; more = 0;
        for (int i = 0; i < chats; ++i) {
            Chat * c = list[i];
            memcpy(c->text + c->stored + 1, r.part[i].tokens, (size_t) r.part[i].count*4);
            c->stored += r.part[i].count; c->count += r.part[i].count;
            more |= !r.part[i].over;
        }
    }
}
static void go(Chat * c, int tokens) { go_on(&c, 1, tokens, ALL, NULL, 0); }
/* The first `tokens` tokens of both texts */
static int alike(const Chat * a, const Chat * b, int tokens) { for (int i = 0; i < tokens; ++i) if (a->text[i] != b->text[i]) return 0; return a->stored + 1 >= tokens && b->stored + 1 >= tokens; }

/* A chat writes for a few rounds and its state is copied. Then it goes back up to `back` tokens, its state comes from the copy into other memory, and it goes on with rounds, or first with a piece of 40 other
   tokens. filled: the copy, the other state and all blocks were full of other values before. Without it they are new */
static Chat * from_copy(int back, int piece, int filled) {
    const mp_piece keep = take(info.saved), to = take(info.state);
    if ((full = filled)) { fill(keep, info.saved); fill(to, info.state); }
    Chat * c = chat();
    const mp_piece own = c->state;
    read_all(c, prompts[1].ids, prompts[1].count);
    go_on(&c, 1, want, 4 + back, NULL, 0);
    const int stored = c->stored, count = c->count;
    int most_back = 0;
    while (most_back < back && count - most_back > 1 && mp_back(e, own.place, stored - most_back - 1)) ++most_back;
    const mp_copy there = {own.place, keep.place}, home = {keep.place, to.place};
    go_on(&c, 1, want, 1, &there, 1);
    if (!mp_back(e, keep.place, stored - most_back)) { bad = 1; printf("the copy can't go back %d tokens\n", most_back); }
    c->stored = stored - most_back; c->count = count - most_back; c->state = to;
    memset(c->text + c->stored + 1, 0, (size_t) (MOST - c->stored)*4);
    if (piece) {
        memcpy(c->text + c->stored, prompts[2].ids, 40*4);
        room(c, c->stored + 40);
        const mp_part p = part(c, 1);
        mp_result r;
        must(mp_read(e, &p, c->text + c->stored, 40, 0, 1, 0, &home, 1), "a piece behind a copy");
        must(mp_wait(e, NULL, NULL, &r), "waiting for it");
        c->stored += 40; c->text[c->stored] = r.part[0].tokens[0];
    }
    go_on(&c, 1, c->count + 40, ALL, &home, !piece);
    full = 0;
    must(mp_give(e, &keep), "giving a copy back"); must(mp_give(e, &own), "giving a state back");
    return c;
}

/* Chat a: a short prompt, a question that ends at 1,100 tokens, one of 45 and one of 560, with an answer of 32 tokens each. c: it goes on writing beside a. broken: in front of the third question a's newest
   blocks are filled, which must change the answer */
typedef struct { Chat * a, * c; int rounds[4]; } Course;
static Course course(Chat * a, Chat * c, const int32_t * ids, int broken) {
    static const int lengths[4] = {40, 0, 45, 560};
    Course r = {a, c, {0}};
    for (int i = 0; i < 4; ++i) {
        const int n = i == 1 ? 1100 - a->stored : lengths[i];
        if (broken && i == 2) for (int k = 0; k < info.kinds; ++k) memset(a->at[k][a->stored/info.block], 0x55, info.bytes[k]*(uint64_t) info.block);
        on_purpose = broken;
        read_all(a, ids, n);
        on_purpose = 0;
        if (none) { none = 0; r.rounds[i] = -1; printf("  no first token behind the filled blocks\n"); return r; }
        ids += n;
        if (c) c->count = 1;
        Chat * list[2] = {a, c};
        r.rounds[i] = go_on(list, c ? 2 : 1, 32, ALL, NULL, 0);
    }
    return r;
}
static int same(const Course * x, const Course * y) {
    const int two = x->c && y->c;
    return x->a->stored == y->a->stored && alike(x->a, y->a, x->a->stored + 1) && !memcmp(x->rounds, y->rounds, sizeof x->rounds) && (!two || (x->c->stored == y->c->stored && alike(x->c, y->c, x->c->stored + 1)));
}
static void leftovers(char ** argv, int known) {
    static const char * names[2][3] = {{"new blocks again", "another chat's blocks", "blocks full of 85.3"}, {"", "beside a second chat: another chat's blocks", "beside a second chat: blocks full of 85.3"}};
    static int32_t ids[2048], others[2048];
    for (int i = 0, k = 0, at = 0; i < 2048; ++i) { ids[i] = prompts[k].ids[at++]; if (at == prompts[k].count) { at = 0; k = (k + 1)%known; } }
    for (int i = 0, k = known - 1, at = 0; i < 2048; ++i) { others[i] = prompts[k].ids[at++]; if (at == prompts[k].count) { at = 0; k = (k + known - 1)%known; } }
    char why[512];
    if (!(e = mp_open(argv[1], argv[2], argv[3], getenv("CORE_MODELS"), MOST, why, sizeof why))) { printf("%s\n", why); exit(1); }
    mp_about(e, &info);
    if (getenv("CORE_MODELS")) {
        const int first = info.piece, longest = getenv("WAIT") ? atoi(getenv("WAIT")) : 0;
        const double began = now();
        while (info.piece == first && now() - began < longest*1e3) { nanosleep(&(struct timespec) {0, 50000000}, NULL); mp_about(e, &info); }
        check(info.piece != first, "all units read long prompts");
    }
    printf("%s, %d kinds of blocks, a state of %.1f MB, pieces of %d\n", info.architecture, info.kinds, (double) info.state/1e6, info.piece);
    Course right[2];
    for (int beside = 0; beside < 2; ++beside) for (int how = 0; how < 3; ++how) {      /* how: on new blocks, on those of chat b, and on those of chat b after they were filled */
        if (!beside && !how) right[0] = course(chat(), NULL, ids, 0);                   /* in an engine that had no chat before */
        mp_piece state = {0, 0};
        Chat * c = NULL, * b = NULL;
        lends = how > 0;
        if (how) { b = chat(); read_all(b, others, 1700); go(b, 100); }
        if (beside) { c = chat(); read_all(c, prompts[1].ids, prompts[1].count); go(c, 16); }
        if (how) state = leave(b, 1);
        full = how == 2;
        if (full && info.state) fill(state, info.state);
        Course r = course(how ? chat_on(state) : chat(), c, ids, 0);
        full = 0;
        printf("  %4d tokens, rounds %d %d %d %d\n", r.a->stored, r.rounds[0], r.rounds[1], r.rounds[2], r.rounds[3]);
        if (beside && !how) { right[1] = r; continue; }
        check(same(&r, &right[beside]), names[beside][how]);
        leave(r.a, 0); if (c) leave(c, 0);
    }
    lends = 0;
    Course broken = course(chat(), NULL, ids, 1);
    check(!same(&broken, &right[0]), "a control, where the newest blocks are filled in the middle of the chat, has another answer");
    leave(broken.a, 0); leave(right[0].a, 0); leave(right[1].a, 0); leave(right[1].c, 0);
    for (int k = 0; k < info.kinds; ++k) while (pooled[k]) must(mp_give(e, &pool[k][--pooled[k]]), "giving a block back");
    mp_close(e);
    printf("%s\n", bad ? "NOT GOOD" : "good");
}

static void faults(char ** argv) {
    static const char * names[] = {"rows", "copy", "first", "round", "first"};
    char why[512];
    for (int k = 0; k < 5; ++k) {
        unsetenv("CORE_FAULT");
        if (!(e = mp_open(argv[1], argv[2], argv[3], NULL, MOST, why, sizeof why))) { printf("%s\n", why); exit(1); }
        mp_about(e, &info);
        Chat * c = chat();
        const mp_piece saved = take(info.saved);
        const int n = mp_cut(e, 0, prompts[0].count, 0), closes = k == 4;
        memcpy(c->text, prompts[0].ids, (size_t) n*4);
        room(c, n + 64);
        setenv("CORE_FAULT", names[k], 1);
        mp_part p = part(c, 1);
        mp_result r;
        int result = mp_read(e, &p, c->text, n, 0, 1, 0, NULL, 0);
        if (!k && result == MP_OK) result = mp_wait(e, NULL, NULL, &r);        /* a piece that the engine reads in several parts only begins there */
        if (k) {
            must(result, "a piece");
            must(mp_wait(e, NULL, NULL, &r), "waiting for a piece");
            c->stored = n; c->text[n] = r.part[0].tokens[0];
            p = part(c, want);
            const mp_copy keep = {c->state.place, saved.place};
            must(mp_round(e, &p, 1, &keep, k == 1), "a round");
            const double began = now();
            if (!closes) result = mp_wait(e, NULL, NULL, &r);
            if (now() - began > 1500) { printf("waited %.0f ms\n", now() - began); bad = 1; }
        }
        printf("%s: %s\n", names[k], closes ? "closed without waiting for the round" : result == MP_OK ? "NO ERROR" : mp_error(e));
        if (!closes) check(result != MP_OK && mp_round(e, &p, 1, NULL, 0) != MP_OK && mp_read(e, &p, c->text, n, 0, 1, 0, NULL, 0) != MP_OK && !mp_back(e, c->state.place, n), "  every later call fails too");
        const double began = now();
        mp_close(e);
        printf("  closed after %.0f ms\n", now() - began);
        if (now() - began > 3000) bad = 1;
        free(c);
    }
    printf("%s\n", bad ? "NOT GOOD" : "good");
}
int main(int argc, char ** argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc < 5) { printf("usage: t_engine_state KERNELS TARGET DRAFT PROMPTS [TOKENS]\n"); return 1; }
    if (argc > 5) want = atoi(argv[5]);
    int known = 0;
    static char line[1 << 16];
    FILE * f = fopen(argv[4], "r");
    while (f && known < 8 && fgets(line, sizeof line, f)) {
        char * at = strtok(line, " \n");
        if (!at) continue;
        Prompt * p = &prompts[known++];
        snprintf(p->name, sizeof p->name, "%s", at);
        while ((at = strtok(NULL, " \n")) && p->count < 512) p->ids[p->count++] = atoi(at);
    }
    if (known < 4) { printf("fewer than four prompts\n"); return 1; }
    if (getenv("FAULTS")) { faults(argv); return bad; }
    if (getenv("LEFTOVERS")) { leftovers(argv, known); return bad; }
    char why[512];
    const double opened = now();
    if (!(e = mp_open(argv[1], argv[2], argv[3], NULL, MOST, why, sizeof why))) { printf("%s\n", why); return 1; }
    mp_about(e, &info);
    printf("%s, open after %.1f s: %d rows, %d chats at once, pieces of %d, a state of %.1f MB, a copy of %.1f MB\n", info.architecture, (now() - opened)/1e3, info.rows, info.together, info.piece,
        (double) info.state/1e6, (double) info.saved/1e6);
    if (!info.state || !info.saved) { printf("this model has no states\n"); return 1; }

    /* Each alone */
    Chat * alone[4];
    int alone_rounds[4];
    for (int i = 0; i < 4; ++i) {
        alone[i] = chat();
        const double ms = read_all(alone[i], prompts[i].ids, prompts[i].count), began = now();
        const int rounds = alone_rounds[i] = go_on(&alone[i], 1, want, ALL, NULL, 0);
        printf("%-8s prompt %3d in %5.1f ms on new memory, %d tokens in %d rounds of %.1f ms\n", prompts[i].name, prompts[i].count, ms, alone[i]->count, rounds, (now() - began)/rounds);
    }

    /* On states that were used before */
    mp_piece used = leave(alone[3], 1);
    for (int i = 0; i < 3; ++i) {
        Chat * c = chat_on(used);
        const double ms = read_all(c, prompts[i].ids, prompts[i].count);
        printf("%-8s prompt %3d in %5.1f ms on a used state\n", prompts[i].name, prompts[i].count, ms);
        go(c, want);
        check(alike(c, alone[i], prompts[i].count + want), "the same answer on a state that another chat has used");
        used = leave(c, 1);
    }

    /* On memory that is full of other values. The engine empties what a new chat needs empty, and a copy brings all that a chat needs. The draft's guesses have to be the same as well, so also as many rounds */
    full = 1;
    for (int i = 0; i < 3; ++i) {
        fill(used, info.state);
        Chat * c = chat_on(used);
        read_all(c, prompts[i].ids, prompts[i].count);
        const int rounds = go_on(&c, 1, want, ALL, NULL, 0);
        check(alike(c, alone[i], prompts[i].count + want) && rounds == alone_rounds[i], "the same answer and as many rounds on blocks and a state full of other values");
        used = leave(c, 1);
    }
    {
        const mp_piece keep = take(info.saved);
        Chat * c = chat();
        const mp_piece own = c->state;
        read_all(c, prompts[0].ids, prompts[0].count);
        const mp_copy there = {own.place, keep.place}, back = {keep.place, used.place};
        fill(keep, info.saved); fill(used, info.state);
        go_on(&c, 1, want, 2, &there, 1);
        c->stored = prompts[0].count; c->count = 1; c->state = used;
        const int rounds = go_on(&c, 1, want, ALL, &back, 1);
        check(alike(c, alone[0], prompts[0].count + want) && rounds == alone_rounds[0], "the same answer and as many rounds from a copy, with the copy and the state full of other values before");
        used = leave(c, 1);
        must(mp_give(e, &keep), "giving a copy back"); must(mp_give(e, &own), "giving a state back");
    }
    full = 0;
    must(mp_give(e, &used), "giving a state back");
    for (int piece = 0; piece < 2 && prompts[2].count >= 40; ++piece) for (int back = 0; back < 4; ++back) {
        Chat * x = from_copy(back, piece, 0), * y = from_copy(back, piece, 1);
        char what[160];
        snprintf(what, sizeof what, "from a copy, back up to %d tokens, then %s: the same on memory full of other values", back, piece ? "a piece and rounds" : "rounds");
        check(x->stored == y->stored && alike(x, y, x->stored + 1), what);
        leave(x, 0); leave(y, 0);
    }

    /* A long prompt in the pieces that the engine likes best, and in shorter ones. The draft has to know all of it too, so also as many rounds */
    {
        static int32_t ids[LONG];
        for (int i = 0, k = 0, at = 0; i < LONG; ++i) { ids[i] = prompts[k].ids[at++]; if (at == prompts[k].count) { at = 0; k = (k + 1)%known; } }
        Chat * two[2];
        double ms[2]; int rounds[2];
        for (int i = 0; i < 2; ++i) {
            most = i ? 256 : ALL;
            two[i] = chat();
            ms[i] = read_all(two[i], ids, LONG);
            rounds[i] = go_on(&two[i], 1, want, ALL, NULL, 0);
        }
        most = ALL;
        printf("%d tokens in %.1f ms, pieces of at most 256: %.1f ms. %d and %d rounds\n", LONG, ms[0], ms[1], rounds[0], rounds[1]);
        check(alike(two[0], two[1], LONG + want) && rounds[0] == rounds[1], "a long prompt: the same answer and as many rounds for both sizes of pieces");
        leave(two[0], 0); leave(two[1], 0);
    }

    /* A second question, first without any other chat, then two chats in turns */
    const int first = 24;
    Chat * second[2], * turns[2];
    for (int i = 0; i < 2; ++i) { second[i] = chat(); read_all(second[i], prompts[i].ids, prompts[i].count); go(second[i], first); ask_more(second[i], &prompts[2 + i]); go(second[i], want); }
    for (int i = 0; i < 2; ++i) { turns[i] = chat(); read_all(turns[i], prompts[i].ids, prompts[i].count); }
    for (int step = 0; turns[0]->count < first || turns[1]->count < first; ++step) { Chat * c = turns[step%2]; if (c->count < first) go_on(&c, 1, first, 2, NULL, 0); }
    for (int i = 0; i < 2; ++i) ask_more(turns[i], &prompts[2 + i]);
    for (int step = 0; turns[0]->count < want || turns[1]->count < want; ++step) { Chat * c = turns[step%2]; if (c->count < want) go_on(&c, 1, want, 3, NULL, 0); }
    for (int i = 0; i < 2; ++i) {
        check(alike(turns[i], alone[i], prompts[i].count + first), "in turns: the first answer as alone");
        check(alike(turns[i], second[i], second[i]->stored + 1), "in turns: the second question's answer as alone");
        leave(turns[i], 0); leave(second[i], 0);
    }

    /* Three at once */
    Chat * three[3];
    for (int i = 0; i < 3; ++i) { three[i] = chat(); read_all(three[i], prompts[i].ids, prompts[i].count); }
    go_on(three, 3, want, ALL, NULL, 0);
    for (int i = 0; i < 3; ++i) { check(alike(three[i], alone[i], prompts[i].count + want), "three at once: the same answer as alone"); leave(three[i], 0); }

    /* A copy behind the prompt, and another chat that goes on from it */
    const mp_piece saved = take(info.saved);
    Chat * a = chat(), * b = chat();
    read_all(a, prompts[0].ids, prompts[0].count);
    const mp_copy keep = {a->state.place, saved.place};
    go_on(&a, 1, want, ALL, &keep, 1);
    check(alike(a, alone[0], prompts[0].count + want), "the same answer after a copy was made");
    check(mp_back(e, saved.place, prompts[0].count) && !mp_back(e, saved.place, prompts[0].count + 1) && !mp_back(e, a->state.place, prompts[0].count), "the copy is at the prompt's end, and the state no more");
    mp_copy copies[MP_KINDS*ENTRIES + 1];
    int copied = 0;
    memcpy(b->text, a->text, (size_t) (prompts[0].count + 1)*4); b->stored = prompts[0].count; b->count = 1;
    room(b, b->stored);
    for (int k = 0; k < info.kinds; ++k) for (int i = 0; i*info.block < b->stored; ++i) copies[copied++] = (mp_copy) {a->table[k][i], b->table[k][i]};
    copies[copied++] = (mp_copy) {saved.place, b->state.place};
    go_on(&b, 1, want, ALL, copies, copied);
    check(alike(b, alone[0], prompts[0].count + want), "the same answer from the copy");
    must(mp_give(e, &saved), "giving a copy back");

    /* Going back inside the last rounds, as far as it goes and less far */
    int backs = 0;
    for (int turn = 0; turn < 6; ++turn) {
        b = chat_on(leave(b, 1));
        read_all(b, prompts[1].ids, prompts[1].count);
        go_on(&b, 1, want, 4 + turn, NULL, 0);
        int back = 0;
        while (b->count - back > 1 && mp_back(e, b->state.place, b->stored - back - 1)) ++back;
        if (back > turn%3) back -= turn%3;
        b->stored -= back; b->count -= back; backs += back;
        memset(b->text + b->stored + 1, 0, (size_t) (MOST - b->stored)*4);
        go(b, want);
        if (!alike(b, alone[1], prompts[1].count + want)) { printf("another answer after going back %d tokens\n", back); bad = 1; }
    }
    printf("went back %d tokens in 6 chats\n", backs);
    check(backs > 0, "going back is possible");

    /* Going back and reading as many other tokens. The chat then has as many as before, so only their text tells that the last round isn't the one before the next */
    mp_piece spare = take(info.state);
    int changed = 0;
    for (int back = 1; back <= 8; ++back) for (int pieces = 1; pieces <= 2 && pieces <= back; ++pieces) for (int rounds = 4; rounds <= 5; ++rounds) {
        b = chat_on(leave(b, 1));
        read_all(b, prompts[1].ids, prompts[1].count);
        go_on(&b, 1, want, rounds, NULL, 0);
        const int end = b->stored, first_ones = prompts[1].count, to = b->count + 16;
        if (b->count <= back || !mp_back(e, b->state.place, end - back)) continue;
        b->stored -= back;
        read_on(b, prompts[2].ids, back, pieces == 1 ? back : (back + 1)/2);
        go(b, to);
        Chat * fresh = chat_on(spare);
        read_all(fresh, prompts[1].ids, first_ones);
        read_on(fresh, b->text + first_ones, end - first_ones, 16);
        fresh->count = to - 16;
        go(fresh, to);
        if (!alike(b, fresh, first_ones + to)) { printf("another answer after %d other tokens in %d pieces behind %d rounds\n", back, pieces, rounds); bad = 1; }
        ++changed;
        spare = leave(fresh, 1);
    }
    printf("other tokens were read in %d chats\n", changed);
    check(changed > 8, "the same answer as a chat that had these tokens from the start");

    /* Another chat's tokens come into the state of a chat that wants to go on writing */
    for (int rounds = 4; rounds <= 5; ++rounds) {
        b = chat_on(leave(b, 1));
        read_all(b, prompts[1].ids, prompts[1].count);
        go_on(&b, 1, want, rounds, NULL, 0);
        room(b, b->stored + 64);
        Chat * x = chat_on(spare);
        room(x, 8);
        const mp_part p = part(x, 1), then = part(b, want - b->count);
        const mp_copy over = {alone[0]->state.place, b->state.place};
        mp_result r;
        must(mp_read(e, &p, prompts[2].ids, 5, 1, 0, 0, &over, 1), "a piece of another chat");
        must(mp_wait(e, NULL, NULL, &r), "waiting for it");
        refused(mp_round(e, &then, 1, NULL, 0), "a round on a state that now has other tokens");
        spare = leave(x, 1);
    }

    /* Two states in one piece of memory, in turns: the one is saved and the other comes back, in one call */
    {
        const mp_piece keep0 = take(info.saved), keep1 = take(info.saved);
        Chat * x = chat(), * y = chat_on(spare);
        const mp_piece own = x->state;
        read_all(x, prompts[0].ids, prompts[0].count);
        read_all(y, prompts[1].ids, prompts[1].count);
        const mp_copy one = {own.place, keep0.place}, two[2] = {{spare.place, keep1.place}, {keep0.place, spare.place}}, back = {keep1.place, own.place};
        go_on(&x, 1, want, 1, &one, 1);
        x->stored = prompts[0].count; x->count = 1; x->state = spare;
        go_on(&x, 1, want, ALL, two, 2);
        check(alike(x, alone[0], prompts[0].count + want), "saved and exchanged in one call: the same answer");
        y->state = own;
        go_on(&y, 1, want, ALL, &back, 1);
        check(alike(y, alone[1], prompts[1].count + want), "and the same answer from what was saved");
        must(mp_give(e, &keep0), "giving a copy back"); must(mp_give(e, &keep1), "giving a copy back");
        leave(x, 1); leave(y, 0);
    }

    /* A round too many: the answer is over, and an empty round is still under way */
    {
        Chat * x = chat_on(spare);
        mp_result r;
        read_all(x, prompts[1].ids, prompts[1].count);
        room(x, x->stored + 64);
        for (int k = 0; k < 2; ++k) { const mp_part p = part(x, 1); must(mp_round(e, &p, 1, NULL, 0), "a round"); }
        must(mp_wait(e, NULL, NULL, &r), "waiting for a round");
        check(r.part[0].count == 1 && r.part[0].over == MP_LIMIT, "an answer of one token ends with it");
        x->text[x->stored + 1] = r.part[0].tokens[0]; ++x->stored; ++x->count;
        const mp_part p = part(x, 8);
        refused(mp_round(e, &p, 1, NULL, 0), "a round behind the end of all answers");
        must(mp_wait(e, NULL, NULL, &r), "waiting for the empty round");
        check(!r.part[0].count, "the empty round brings nothing");
        go(x, want);
        check(alike(x, alone[1], prompts[1].count + want), "the same answer after that");
        leave(x, 0);
    }

    /* What has to be refused. Nothing may change by it */
    printf("refused:\n");
    Chat * c = chat_on(leave(b, 1));
    read_all(c, prompts[2].ids, prompts[2].count);
    go_on(&c, 1, want, 3, NULL, 0);
    room(c, c->stored + 64);
    const mp_piece fresh = take(info.state), other = take(info.saved);
    const int32_t * ids = prompts[1].ids;
    mp_part p = part(c, want - c->count);
    p.state = 0; refused(mp_read(e, &p, ids, 5, 0, 1, 0, NULL, 0), "no state");
    p.state = other.place; refused(mp_read(e, &p, ids, 5, 0, 1, 0, NULL, 0), "a piece for copies as state");
    p.state = c->table[0][0]; refused(mp_read(e, &p, ids, 5, 0, 1, 0, NULL, 0), "a block as state");
    p.state = fresh.place; refused(mp_read(e, &p, ids, 5, 0, 1, 0, NULL, 0), "a state without tokens");
    p.chat = 1000; refused(mp_round(e, &p, 1, NULL, 0), "a round on a state without tokens");
    p = part(c, 8); p.stored += 1; refused(mp_read(e, &p, ids, 5, 0, 1, 0, NULL, 0), "more tokens than the state has");
    p = part(c, 8); p.stored = 10; refused(mp_round(e, &p, 1, NULL, 0), "going back too far");
    p = part(c, 8); p.text = alone[0]->text; refused(mp_read(e, &p, ids, 5, 0, 1, 0, NULL, 0), "another chat's text");
    p = part(c, 8); p.text = NULL; refused(mp_read(e, &p, ids, 5, 0, 1, 0, NULL, 0), "no text");
    p = part(c, want - c->count);
    const mp_copy empty = {fresh.place, other.place}, block = {c->state.place, c->table[0][0]}, self = {c->state.place, c->state.place}, fine = {c->state.place, other.place};
    refused(mp_read(e, &p, ids, 5, 0, 1, 0, &empty, 1), "a copy of a state without tokens");
    refused(mp_read(e, &p, ids, 5, 0, 1, 0, &block, 1), "a copy of a state into a block");
    refused(mp_read(e, &p, ids, 5, 0, 1, 0, &self, 1), "a copy onto itself");
    mp_part two[2] = {p, p};
    two[1].chat = 1001; refused(mp_round(e, two, 2, NULL, 0), "two chats on one state");
    must(mp_round(e, &p, 1, NULL, 0), "a round");
    check(!mp_back(e, c->state.place, c->stored), "no going back while a round is under way");
    refused(mp_round(e, &p, 1, &fine, 1), "a copy while a round is under way");
    refused(mp_give(e, &c->state), "giving back a state that is written");
    must(mp_soon(e, prompts[3].ids, 0, prompts[3].count), "tokens that come soon, beside a round");
    mp_result r;
    must(mp_wait(e, NULL, NULL, &r), "waiting for a round");
    memcpy(c->text + c->stored + 1, r.part[0].tokens, (size_t) r.part[0].count*4);
    c->stored += r.part[0].count; c->count += r.part[0].count;
    go(c, want);
    check(alike(c, alone[2], prompts[2].count + want), "the same answer after all that was refused");

    must(mp_give(e, &fresh), "giving a state back"); must(mp_give(e, &other), "giving a copy back");
    leave(c, 0); leave(a, 0);
    for (int i = 0; i < 3; ++i) leave(alone[i], 0);
    mp_close(e);
    printf("%s\n", bad ? "NOT GOOD" : "good");
    return bad;
}
