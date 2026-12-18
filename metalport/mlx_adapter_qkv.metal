// Two SIMD groups compute opposite halves of a 16-token x 128-channel
// adapter tile. Then each group normalizes whole rows of a single head.
using namespace mlx::steel;
const int rank = low_shape[2], n = low_shape[1], width = weight_shape[0];
const int heads = width / 384;
const int row0 = 16 * threadgroup_position_in_grid.y;
const int col = threadgroup_position_in_grid.x;
const int section = col / heads;
const int sg = thread_index_in_threadgroup / 32;
const int lane = thread_index_in_threadgroup % 32;
const int tile_rows = min(16, n - row0);
device bfloat* dest = (section == 0 ? queries : (section == 1 ? keys : values))
                       + (col % heads) * PITCH * 128;
threadgroup bfloat work[16 * 128];
if (tile_rows > 0) {
    auto a = low + row0 * rank;
    auto b = weight + (col * 128 + sg * 64) * rank;
    auto result = gemm_loop<bfloat, 16, 64, 32, 64, false, true, false, true, true, float>(
        a, b, rank, rank, rank, rank / 64, tile_rows, 64);
    result.template store<bfloat, 128, 1>(work + sg * 64);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
STEEL_PRAGMA_UNROLL
for (int i = 0; i < 8; ++i) {
    const int inner = sg + 2 * i;
    const int row = row0 + inner;
    const int channel = lane * 4;
    if (row >= PITCH) continue;
    auto out = reinterpret_cast<device bfloat4*>(dest + row * 128 + channel);
    if (row >= n) {
        *out = bfloat4(0);
        continue;
    }
    const int offset = row * width + col * 128 + channel;
    bfloat4 data = *reinterpret_cast<const device bfloat4*>(base + offset)
                 + *reinterpret_cast<threadgroup bfloat4*>(work + inner * 128 + channel);
    if (section != 2) {
        float acc = 0.f;
        for (int j = 0; j < 4; ++j) {
            float v = float(data[j]);
            acc += v * v;
        }
        float inv = metal::precise::rsqrt(simd_sum(acc) / 128.f + 1.e-5f);
        // Exchange split rotary halves across 12 lanes, preserving the
        // intermediate BF16 roundings of prepare_qkv.
        ushort peer_lane = lane < 12 ? lane + 12 : (lane < 24 ? lane - 12 : lane);
        for (int j = 0; j < 4; ++j) {
            int d = channel + j;
            bfloat y = bfloat(float(data[j]) * inv) * (section ? qkw[d] : qqw[d]);
            float peer = simd_shuffle(float(y), peer_lane);
            if (d < 96) {
                int index = row * 96 + d;
                volatile bfloat left = y * cosine[index];
                volatile bfloat right = bfloat(d < 48 ? -peer : peer) * sine[index];
                y = bfloat(left + right);
            }
            data[j] = y;
        }
    }
    *out = data;
}
