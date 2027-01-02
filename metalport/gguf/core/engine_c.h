/* The border between the engine (C++ with Metal) and everything around it: worker, turns, the store of chats. Plain C, so either side can be
   written in another language. Nothing throws across it. Every call returns MP_OK or MP_FAILED, and mp_error says why. Wrong requests are found
   before anything is sent, and change nothing. After any other failure the engine has stopped: every later call fails, and it can only be closed.

   One call at a time, from any thread: none may begin before the last one has returned, and if they come from different threads, something has to hand over between
   them (a lock, a join). mp_wait asks `stop` on its own thread. What a call is given by pointer it has copied when it returns, blocks of memory excepted.

   Who owns what:
   - The engine owns its weights and working places.
   - The caller owns the chats. Their memory comes in blocks from mp_take and goes back with mp_give. The engine keeps no list of chats.
   - A block that a piece or round uses or copies must not be given back or written until mp_wait has returned that piece or round. The same holds for states.

   States: some models mix all tokens of a chat into a state of a fixed size (mp_info.state isn't 0). Then a chat needs one of those too, besides its blocks.
   - The caller takes it with mp_take(info.state) and names it in every part of this chat. Only the engine writes there, also what it needs to know about it.
   - With `stored` = 0 the engine empties it first, so a state can go from a finished chat to a new one.
   - A state can only go back a few tokens: see mp_back. For places further back the caller keeps copies, each in a piece of info.saved bytes. */
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mp_engine mp_engine;
enum { MP_OK = 0, MP_FAILED = 1 };
enum { MP_KINDS = 4, MP_CHATS = 8, MP_ROWS = 16, MP_ENDS = 10 };

typedef struct {
    char architecture[64];
    int32_t vocab;
    int32_t context;        /* most tokens of a chat */
    int32_t piece;          /* most tokens of a prompt in one mp_read at the moment. How to divide a prompt: mp_cut */
    int32_t rows;           /* most rows of a chat in a round, at most MP_ROWS */
    int32_t together;       /* most chats in a round, at most MP_CHATS */
    int32_t ahead;          /* most rounds under way */
    int32_t drafts;         /* 1: it guesses */
    int32_t block;          /* tokens of a block */
    int32_t kinds;          /* kinds of blocks that a chat needs, at most MP_KINDS */
    int32_t window[MP_KINDS];       /* how many rows a row sees in this kind, itself included. 0: all before it */
    uint64_t bytes[MP_KINDS];       /* of one token */
    uint64_t state;         /* bytes of a chat's state. 0: this model has none */
    uint64_t saved;         /* bytes of a copy of it */
    int32_t neural;         /* 1: on this Mac the Neural Engine can help this model with long prompts, if CORE_LONG asks for it. `piece` grows when it is ready. 0: it is never used */
} mp_info;

/* kernels: the folder with the engine's .metal files. model and draft: GGUF files. draft NULL: answers without guesses, one row a round. models: a folder of Core ML models, with which
   the Neural Engine and the processor help with long prompts. NULL: the GPU reads them alone. context: most tokens of a chat, rounded up to whole blocks.
   NULL: it failed, and error holds the reason. */
/* A quick look at a model file and its draft (or NULL) without loading them: MP_OK if they can be read whole and are of a kind that this engine has. Else error holds the reason. */
int mp_look(const char * model, const char * draft, char * error, size_t error_size);
mp_engine * mp_open(const char * kernels, const char * model, const char * draft, const char * models, int32_t context, char * error, size_t error_size);
void mp_close(mp_engine *);         /* after the last block was given back. Waits for what is under way */
void mp_about(const mp_engine *, mp_info * to);
const char * mp_error(const mp_engine *);       /* of the last call that failed */
const char * mp_notes(const mp_engine *);       /* kernel files that don't compile on this Mac, so that slower ways are used. Empty: none */

/* Memory for one block: info.bytes*info.block bytes of its kind. Or for a state or a copy of one: exactly info.state or info.saved bytes. New memory is slow when it is used for the
   first time, so for states it pays to keep one ready. place: what goes into the tables, never 0. at: for the processor. NULL: the system
   has no more, and then mp_take has failed without harm. */
typedef struct { void * at; uint64_t place; } mp_piece;
int mp_take(mp_engine *, uint64_t bytes, mp_piece * to);
int mp_give(mp_engine *, const mp_piece *);     /* macOS has it back at once, or if something of the same chat is under way, when all of that has been waited for */

/* A whole block, copied before anything else of the same piece or round happens, and after all that is under way.
   Several copies happen one after the other, as they stand here: a state can be saved and then get another chat's tokens in one call. What a copy of a state has written, no other one of the same call may touch.
   Also from a state to a copy, back, or between two of a kind, but only when nothing is under way. It copies the newest tokens that the state has, and how far it can go back from there. The
   chat of this piece or round may be one of the two: a state that is copied first and then written, or one that comes from a copy and then goes on. */
typedef struct { uint64_t from, to; } mp_copy;

/* How tokens are chosen. temperature 0: always the best one, and the rest doesn't matter. top_k 0, top_p 1 and min_p 0 are off. With the same seed a
   text goes on in the same way, whatever was guessed. ends: tokens that end the answer. They count as its last token. */
typedef struct {
    double temperature, top_p, min_p;
    int32_t top_k, ends_count;
    uint64_t seed;
    int32_t ends[MP_ENDS];
} mp_choice;

/* One chat in a piece or round. */
typedef struct {
    uint64_t chat;          /* the caller's number for it, never used twice, never 0 */
    int32_t stored;         /* tokens that the caller has accepted. What is under way comes behind them, and the engine knows how much that is */
    int32_t entries;        /* of each table */
    const uint64_t * table[MP_KINDS];       /* entry i: the place of tokens i*block and following, 0: no row sees them */
    uint64_t state;         /* the place of the chat's state, 0 if this model has none. If it can't go on from `stored` tokens (mp_back), or had other tokens than `text`, the call fails */
    mp_choice choice;       /* a piece needs it only with `last` */
    /* Only for a round, and only if the round before (without one, or with one piece in between) was not of the same chats in the same order, each
       where it is now. Then the engine begins anew with them, which costs one more pass of the draft. Otherwise it goes on by what it knows. */
    const int32_t * text;   /* the stored tokens. If the model has states, mp_read needs them too */
    int32_t token;          /* the newest one, behind them, not in memory yet */
    int32_t left;           /* how many more the answer may get, at least 1. A piece needs it only with guesses */
} mp_part;

/* How many of the `left` tokens of a prompt that are still to be read the next mp_read should take, behind so many stored ones. Ask before each piece: the best size depends on
   what is in front, and it grows some time after mp_open, when the Neural Engine is ready for long prompts. guesses: how many of the `left` tokens, the last ones, are a likely beginning of
   the answer. They and the prompt's last token then come in the same piece. 0: there is nothing to divide. */
int32_t mp_cut(const mp_engine *, int32_t stored, int32_t left, int32_t guesses);
/* These tokens of a chat will be read soon: tokens[known] to tokens[count - 1], with all tokens before them in front. Some models look up something on the disk for every token, and the engine
   does that in the background from now on. It only saves time and never changes a result. Allowed at any moment, also while pieces or rounds are under way, and nobody has to read them in the end. */
int mp_soon(mp_engine *, const int32_t * tokens, int32_t known, int32_t count);
/* 1: this state or copy can go on from `stored` tokens, 0: it can't. That is where it is, a few tokens before, inside the last round, and often the round or piece before that one too. So an answer that ends
   inside a round, at a stop text for example, can usually go on from there. 0 also while something of this chat is under way. Always 1 if the model has no states. */
int32_t mp_back(const mp_engine *, uint64_t state, int32_t stored);
/* Reads tokens behind a chat. more: tokens of the same prompt that other pieces will bring later. Nobody sees all of a long prompt at its end, so this saves
   work. last: also chooses the first token of the answer. Only when nothing is under way.
   guesses: 0 to MP_ROWS - 1, only with `last`. So many of these tokens, the last ones, are no part of the prompt but a likely beginning of the answer, for
   example silent markup. They are checked in the same piece, like guesses in a round: the result has those that came true and the token behind them.
   The prompt's last token has to be in the same piece: mp_cut sees to that. */
int mp_read(mp_engine *, const mp_part *, const int32_t * tokens, int32_t count, int32_t more, int32_t last, int32_t guesses, const mp_copy *, int32_t copies);
/* One round for these chats, each goes on by one token or more. Together at most MP_ROWS rows, so each chat gets info.rows or its share of them. There
   has to be room for info.rows rows behind everything under way. If a round is under way already, it has the same chats in the same order. */
int mp_round(mp_engine *, const mp_part *, int32_t parts, const mp_copy *, int32_t copies);

enum { MP_GOES_ON = 0, MP_END, MP_LIMIT, MP_HALT, MP_FAULT };      /* FAULT: a score was no number. The tokens before it still count */
typedef struct {
    int32_t count;          /* new tokens. All but the last are in memory now, and so is the one that was the newest before (or the prompt) */
    int32_t rows;           /* that were checked: the newest token and the guesses behind it. A piece: the prompt's last token and its guesses, but 1 if this
                               model can't check guesses there, and 0 if it was given none. 0 also for an answer that was over already */
    int32_t over;           /* why the answer is over, MP_GOES_ON if it isn't. A round that was sent before this was known brings 0 tokens for it */
    int32_t tokens[MP_ROWS];
} mp_gain;
typedef struct {
    double ms;              /* since it was sent, or since the result before this one if that was later */
    int32_t stopped;        /* 1: nobody wanted the piece any more, or the Neural Engine failed, and the chat is as before. To go on, ask mp_cut and read again */
    int32_t parts;
    mp_gain part[MP_CHATS]; /* of a piece: the first token, if it was the last piece, and more if guesses came true */
} mp_result;
/* The oldest piece or round that is under way. stop (or NULL) is asked about every millisecond while a piece is read. Anything but 0 ends it as soon as
   the chip can, and its tokens don't count. It may not call the engine. */
int mp_wait(mp_engine *, int32_t (*stop)(void * self), void * self, mp_result * to);

#ifdef __cplusplus
}
#endif
