/* Single rows of a large table that stays on the SSD, kept in memory of their own.
 *
 * Some models look up a few short rows for every token, at places that a hash of the last tokens spreads over gigabytes. Through a mapped file each
 * row costs a whole page of memory and a request of that size. Here it costs its own bytes and one read of 4 KiB past the system's file memory, and
 * many threads read at once.
 *
 * mp_rows_ahead() asks for rows and returns at once. mp_rows_get() copies rows out and returns when all are there. Asking ahead only saves time, it
 * never changes what get returns. Any number of threads may call both at the same time. The reading threads sleep while there is nothing to read.
 * Rows stay until the memory is full; then those leave first that were not asked for again. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct mp_rows mp_rows;

typedef struct mp_rows_stats {
    uint64_t asked, missing;            /* rows that get was asked for, and those of them that nobody had asked for before */
    uint64_t ahead, ahead_missing;      /* the same for ahead */
    uint64_t failed;                    /* reads that failed */
    double waited_ms;                   /* how long the calls of get took, all together */
} mp_rows_stats;

/* offset: where row 0 begins in the file. memory_bytes: the most that rows and their index take, used only as rows arrive. readers: 32 to 64 is best.
 * NULL: it did not work, and error (may be NULL) says why. */
mp_rows * mp_rows_open(const char * path, uint64_t offset, uint32_t row_bytes, uint64_t rows, uint64_t memory_bytes, int readers, char * error, size_t error_bytes);
/* No other call may be running. Rows that were asked for ahead and not read yet are given up. */
void mp_rows_close(mp_rows * store);
void mp_rows_ahead(mp_rows * store, const int32_t * rows, size_t count);
/* out gets count * row_bytes bytes, in the order of rows. 0: done. -1: a row is outside the table or could not be read, out is not complete. */
int mp_rows_get(mp_rows * store, const int32_t * rows, size_t count, void * out);
void mp_rows_read_stats(mp_rows * store, mp_rows_stats * stats);

#ifdef __cplusplus
}
#endif
