// For t_output: a product with Q8_0 weights for the Neural Engine whose weights have 15 bits, as a high and a low part. Inputs as in qwen4/neural.metal, the order of columns too.
struct Hand { int inputs, outputs, wide, what; };      // wide: outputs of this product. what: 0 writes the high lines and the low ones behind them, 1 only the high ones, 2 only the low ones
// scales: those of neural_scales_q8, a step for 127 codes. The step here is 128 times finer, so the largest weight is 127*128
kernel void output_open(device const uchar * w [[buffer(1)]], device const float * scales [[buffer(2)]], device char2 * out [[buffer(3)]], constant Hand & p [[buffer(30)]],
        uint at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = at*8 + sg, pairs = p.inputs/64;
    const float more = 128/scales[row];
    device char2 * high = out + ulong(row)*(p.inputs/2) + lane, * low = high + (p.what ? 0 : ulong(p.wide)*(p.inputs/2));
    for (uint b = 0; b < pairs; ++b) {
        device const uchar * z = w + (ulong(row)*pairs + b)*68;
        const float2 v = float2(*(device const half *) z, *(device const half *) (z + 34))*float2(as_type<char>(z[2 + lane]), as_type<char>(z[36 + lane]));
        const float2 whole = clamp(rint(v*more), -16256.f, 16256.f), h = rint(whole/128);
        if (p.what != 2) high[b*32] = char2(h);
        if (p.what != 1) low[b*32]  = char2(whole - 128*h);
    }
}
// neural_inputs for inputs in FP32
kernel void output_inputs(device const float * x [[buffer(1)]], device char2 * out [[buffer(2)]], device float * steps [[buffer(3)]], constant Hand & p [[buffer(30)]],
        uint token [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int parts = p.inputs/64;
    x += ulong(token)*p.inputs + lane;
    device char2 * high = out + ulong(2*token)*(p.inputs/2) + lane, * low = high + p.inputs/2;
    float top = 0;
    for (int g = 0; g < parts; ++g) top = max(top, max(abs(x[64*g]), abs(x[64*g + 32])));
    const float step = max(simd_max(top), 1e-30f)/16256, more = 1/step;
    for (int g = 0; g < parts; ++g) {
        const float2 v = clamp(rint(float2(x[64*g], x[64*g + 32])*more), -16256.f, 16256.f), h = rint(v/128);
        high[32*g] = char2(h);
        low[32*g]  = char2(v - 128*h);
    }
    if (lane == 0) steps[token] = step;
}
// The four sums of a token: inputs high and low (lines 2t and 2t + 1) times weights high and low. They come times 2^-15
kernel void output_add(device const float * steps [[buffer(1)]], device const float4 * scales [[buffer(2)]], device const half4 * highs [[buffer(3)]], device const half4 * lows [[buffer(4)]], device float4 * out [[buffer(5)]],
        constant Hand & p [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const float step = steps[at.y]*256;             // 32768/128
    const ulong a = ulong(2*at.y)*(p.outputs/4), b = a + p.outputs/4;
    out += ulong(at.y)*(p.wide/4);
    for (uint i = at.x*64 + lane; i < at.x*64 + 64; i += 32)
        out[i] = (float4(highs[a + i])*16384 + (float4(highs[b + i]) + float4(lows[a + i]))*128 + float4(lows[b + i]))*step*scales[i];
}
