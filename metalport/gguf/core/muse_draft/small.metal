// The draft's 16 best words of each place through a small copy of the output table: the steps that are the same on all chips. See small.mm.
struct Small { int columns, numbers, eight, words, room; };
constant int WIDTH = 6656, TOKENS = 202048, BEST = 16;

// The input's numbers in the directions in which the small table is kept: [rows][numbers]. A SIMD group makes one number of all rows
kernel void small_ask(device const half * asks [[buffer(1)]], device const half * inputs [[buffer(2)]], device float * z [[buffer(3)]], constant Small & a [[buffer(30)]],
        uint tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort groups [[simdgroups_per_threadgroup]]) {
    const int n = tg*groups + sg;
    if (n >= a.numbers) return;
    float sum[16] = {};
    device const half4 * w = (device const half4 *) (asks + n*WIDTH);
    for (int i = lane; i < WIDTH/4; i += 32) {
        const float4 v = float4(w[i]);
        for (int r = 0; r < rows; ++r) sum[r] += dot(v, float4(((device const half4 *) (inputs + r*WIDTH))[i]));
    }
    for (int r = 0; r < rows; ++r) { const float s = simd_sum(sum[r]); if (lane == 0) z[r*a.numbers + n] = s; }
}
// The same as columns of the small table, in FP16, and their sums of 256. The first `eight` numbers have 8 bits: a column for the upper half of a code, with 16*z, and one
// for the lower half, with z. Only the order of the scores matters, so each row is scaled to fit. A SIMD group for a row
kernel void small_columns(device const float * z [[buffer(1)]], device half * columns [[buffer(2)]], device float * sums [[buffer(3)]], constant Small & a [[buffer(30)]],
        uint r [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    z += r*a.numbers; columns += r*a.columns;
    float top = 1e-20f;
    for (int i = lane; i < a.numbers; i += 32) top = max(top, abs(z[i])*(i < a.eight ? 16.0f : 1.0f));
    const float scale = 1/simd_max(top);
    for (int b = 0; b < a.columns/256; ++b) {
        float sum = 0;
        for (int i = b*256 + lane; i < b*256 + 256; i += 32) {
            const half v = half(z[i < a.eight ? i : i - a.eight]*scale*(i < a.eight ? 16.0f : 1.0f));
            columns[i] = v; sum += v;
        }
        sum = simd_sum(sum);
        if (lane == 0) sums[r*(a.columns/256) + b] = sum;
    }
}
// The words with the highest of these scores: at least `words`, in any order, 0xffffffff behind them. Every thread finds the best of its own share of the words, and the
// floor is the score that `words` of these reach. If more than `room` words reach it, some of them are lost. A thread group of up to 1,024 for a row
kernel void small_pick(device const half * scores [[buffer(1)]], device uint * list [[buffer(2)]], constant Small & a [[buffer(30)]], uint row [[threadgroup_position_in_grid]],
        uint me [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort groups [[simdgroups_per_threadgroup]]) {
    threadgroup half tops[1024], floors[64];
    threadgroup atomic_uint count;
    scores += row*TOKENS; list += row*a.room;
    half top = -INFINITY;
    for (uint i = me; i < uint(TOKENS); i += threads) top = max(top, scores[i]);
    tops[me] = top;
    if (me == 0) atomic_store_explicit(&count, 0, memory_order_relaxed);
    for (uint i = me; i < uint(a.room); i += threads) list[i] = ~0u;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    int reach = 0;
    for (uint i = 0; i < threads; ++i) reach += tops[i] >= top;
    const half mine = simd_max(reach >= a.words ? top : half(-INFINITY));
    if (lane == 0) floors[sg] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    half least = -INFINITY;
    for (ushort i = 0; i < groups; ++i) least = max(least, floors[i]);
    if (top < least) return;
    for (uint i = me; i < uint(TOKENS); i += threads) if (scores[i] >= least) {
        const uint slot = atomic_fetch_add_explicit(&count, 1, memory_order_relaxed);
        if (slot < uint(a.room)) list[slot] = i;
    }
}
// The 16 best of the list by their exact scores, the best first, the lower word before an equal one. A thread for a word, a thread group for a row
kernel void small_best(device const uint * list [[buffer(1)]], device const float * exact [[buffer(2)]], device int * ids [[buffer(3)]], device float * unary [[buffer(4)]], constant Small & a [[buffer(30)]],
        uint row [[threadgroup_position_in_grid]], uint me [[thread_index_in_threadgroup]]) {
    if (int(me) >= a.room) return;
    list += row*a.room; exact += row*a.room;
    const uint word = list[me];
    const float v = exact[me];
    if (word == ~0u) return;
    int better = 0;
    for (int i = 0; i < a.room && better < BEST; ++i) better += exact[i] > v || (exact[i] == v && list[i] < word);
    if (better < BEST) { ids[row*BEST + better] = int(word); unary[row*BEST + better] = v; }
}
