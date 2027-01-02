// Qwen4's draft behind a piece of a prompt: what stands around the large products, which are those of qwen4/piece.metal. The steps are in piece.mm.
constant int WIDTH = 2048, HEAD = 128, SHARED = 2, TAKEN = 5, BLOCK = 256;
constant float EPS = 1e-6f, ROPE = 1e7f;

// The inputs of the target's five layers beside each other in FP16: [row][TAKEN][WIDTH]. Groups: TAKEN x rows, 128 threads of 16 columns each
kernel void qdraft_piece_inputs(device const float4 * x0 [[buffer(1)]], device const float4 * x1 [[buffer(2)]], device const float4 * x2 [[buffer(3)]], device const float4 * x3 [[buffer(4)]], device const float4 * x4 [[buffer(5)]],
        device half4 * out [[buffer(6)]], uint2 at [[threadgroup_position_in_grid]], uint g [[thread_index_in_threadgroup]]) {
    device const float4 * x[5] = {x0, x1, x2, x3, x4};
    device const float4 * from = x[at.x] + at.y*(WIDTH/4) + g*4;
    out += (at.y*TAKEN + at.x)*(WIDTH/4) + g*4;
    for (short i = 0; i < 4; ++i) out[i] = half4(from[i]);
}
// As qdraft_norm, to FP16. Groups: rows, 128 threads
kernel void qdraft_piece_norm(device const float4 * x [[buffer(1)]], device const float4 * weight [[buffer(2)]], device half4 * out [[buffer(3)]],
        uint row [[threadgroup_position_in_grid]], uint g [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float parts[4];
    x += row*(WIDTH/4) + g*4; weight += g*4; out += row*(WIDTH/4) + g*4;
    float sum = 0;
    for (short i = 0; i < 4; ++i) sum += dot(x[i], x[i]);
    sum = simd_sum(sum);
    if (lane == 0) parts[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float s = 1/sqrt((parts[0] + parts[1] + parts[2] + parts[3])/WIDTH + EPS);
    for (short i = 0; i < 4; ++i) out[i] = half4(x[i]*s*weight[i]);
}
// As qdraft_fresh and qdraft_take in one: keys normed and turned, values as they are, straight to the chat's blocks. products: [row][layer][heads 0 and 1 of k, then of v][HEAD]. Groups: 4 heads x rows
struct Store { uint layer, layers, from; };
struct Block { device half * at; };
kernel void qdraft_piece_store(constant Check & c [[buffer(0)]], device const float * products [[buffer(1)]], device const float * gamma [[buffer(2)]], device const Block * table [[buffer(3)]], constant Store & a [[buffer(30)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = c.stored + a.from + at.y;
    device const float * x = products + ((at.y*a.layers + a.layer)*2*SHARED + at.x)*HEAD;
    device half * to = table[t/BLOCK].at + ((a.layer*2*SHARED + at.x)*BLOCK + t%BLOCK)*HEAD;
    if (int(at.x) >= SHARED) { for (int i = lane; i < HEAD; i += 32) to[i] = half(x[i]); return; }
    float sum = 0;
    for (int i = lane; i < HEAD; i += 32) sum += x[i]*x[i];
    const float s = 1/sqrt(simd_sum(sum)/HEAD + EPS);
    for (int i = lane; i < 64; i += 32) {
        const float v = x[i]*s*gamma[i], w = x[i + 64]*s*gamma[i + 64], angle = (c.first + a.from + at.y)*pow(ROPE, -i/64.0f), cosine = cos(angle), sine = sin(angle);
        to[i] = half(v*cosine - w*sine); to[i + 64] = half(v*sine + w*cosine);
    }
}
