// Each SIMD group completes a 16x32 output tile. Preserve BF16 rounding
// after each low-rank dot product and each pointwise operation.
using namespace mlx::steel;
const uint3 tile = threadgroup_position_in_grid;
const int rows = low_shape[0], rank = low_shape[1], channels = weight_shape[0];
const int width = SWIGLU ? channels / 2 : channels;
const int simd = thread_index_in_threadgroup / 32;
const int r = (SWIGLU ? tile.y : tile.x) * 16;
const int c = (SWIGLU ? tile.x : tile.y) * 128 + simd * 32;
const short valid = min(16, rows - r);
auto a = low + r * rank;
auto b = weight + c * rank;
auto g = gemm_loop<bfloat,16,32,32,64,false,true,false,true,true,float>(
    a, b, rank, rank, rank, rank/64, valid, 32);
NAXTile<float,1,2> u;
if constexpr (SWIGLU) {
    u = gemm_loop<bfloat,16,32,32,64,false,true,false,true,true,float>(
        a, b + width * rank, rank, rank, rank, rank/64, valid, 32);
}
const short2 sc = BaseNAXFrag::get_coord();
STEEL_PRAGMA_UNROLL
for (short h = 0; h < 2; ++h) {
    const int row = r + int(sc.y) + 8*h;
    if (row >= rows) continue;
    int mod = 0;
    if constexpr (!SWIGLU) mod = min(uint(ids[row]), uint(gate_shape[0]-1)) * channels;
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 2; ++j) {
        const int col = c + j*16 + int(sc.x);
        const int src = row * channels + col;
        const int dst = row * width + col;
        bfloat4 first = *reinterpret_cast<const device bfloat4*>(base + src);
        bfloat4 second, scale, shortcut;
        if constexpr (SWIGLU) {
            second = *reinterpret_cast<const device bfloat4*>(base + src + width);
        } else {
            scale = *reinterpret_cast<const device bfloat4*>(gate + mod + col);
            shortcut = *reinterpret_cast<const device bfloat4*>(skip + src);
        }
        bfloat4 result;
        STEEL_PRAGMA_UNROLL
        for (short z = 0; z < 4; ++z) {
            volatile bfloat delta = bfloat(g.frag_at(0,j)[4*h+z]);
            bfloat val = first[z] + delta;
            if constexpr (SWIGLU) {
                volatile bfloat up_delta = bfloat(u.frag_at(0,j)[4*h+z]);
                bfloat up = second[z] + up_delta;
                auto y = 1 / (1 + metal::precise::exp(metal::abs(val)));
                bfloat sigmoid = val < 0 ? y : 1-y;
                volatile bfloat silu = val * sigmoid;
                val = silu * up;
            } else {
                volatile bfloat product = val * scale[z];
                val = shortcut[z] + product;
            }
            result[z] = val;
        }
        *reinterpret_cast<device bfloat4*>(out + dst) = result;
    }
}
