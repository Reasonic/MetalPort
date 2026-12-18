// Unmasked self-attention. Consecutive threadgroups visit the query tiles
// of one head, then advance to the next. Input BHSD, output BSHD.
using namespace mlx::steel;
const int length = q_shape[2];
const int heads = q_shape[1];
const int tiles = (length + TILE - 1) / TILE;
const int group = threadgroup_position_in_grid.x;
const int head = group / tiles;
const int row = (group % tiles) * TILE + 16 * (thread_index_in_threadgroup / 32);
const int valid = valid_rows[0];
const int base = head * length * D;
const int start = base + row * D;
const int pitch = D * heads;
using Scores = NAXTile<float, 1, BLOCK/16>;
using Output = NAXTile<float, 1, D/16>;
Output acc;
acc.clear();
float2 maximum(-3.402823466e38f);
float2 total(0);
const short column = Output::NAXFrag_t::get_coord().x;
const float scale = (D == 128 ? 0.08838834764831845f : 0.125f) * 1.44269504089f;
for (int j = 0; j < length; j += BLOCK) {
    Scores scores;
    scores.clear();
    STEEL_PRAGMA_UNROLL
    for (short pair = 0; pair < BLOCK/16; pair += 2) {
        #pragma clang loop unroll_count(2)
        for (short d = 0; d < D/16; ++d) {
            NAXTile<T, 1, 1> query;
            NAXTile<T, 2, 1> keys;
            query.load(q + start + 16*d, D);
            int off = j + pair*16;
            keys.load(k + base + off*D + 16*d, D);
            Scores::NAXFrag_t::mma(scores.frag_at(0,pair), scores.frag_at(0,pair+1),
                query.frag_at(0,0), metal::false_type{},
                keys.frag_at(0,0), keys.frag_at(1,0), metal::true_type{});
        }
    }
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < BLOCK/2; ++i) scores.elems()[i] *= scale;
    if (j + BLOCK > valid) {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < BLOCK/2; ++i)
            if (j + 16*(i/8) + column + i%4 >= valid)
                scores.elems()[i] = -3.402823466e38f;
    }
    float2 next = maximum;
    scores.template row_reduce<MPMax>(next);
    scores.template row_bin_op<MPExp>(next);
    float2 correction = fast::exp2(maximum - next);
    maximum = next;
    total *= correction;
    scores.template row_reduce<MPAdd>(total);
    acc.template row_bin_op<MPMul>(correction);
    simdgroup_barrier(mem_flags::mem_none);
    STEEL_PRAGMA_UNROLL
    for (short d = 0; d < D/16; d += 2) {
        if (d == 6) threadgroup_barrier(mem_flags::mem_none);
        STEEL_PRAGMA_UNROLL
        for (short p = 0; p < BLOCK/16; ++p) {
            NAXTile<T, 1, 2> values;
            int off = j + p*16;
            values.load(v + base + off*D + 16*d, D);
            Output::NAXFrag_t::mma(acc.frag_at(0,d), acc.frag_at(0,d+1),
                scores.frag_at(0,p), metal::false_type{},
                values.frag_at(0,0), values.frag_at(0,1), metal::false_type{});
        }
    }
}
float2 inverse = 1.0f / total;
acc.template row_bin_op<MPMul>(inverse);
acc.store(out + row*pitch + head*D, pitch);
