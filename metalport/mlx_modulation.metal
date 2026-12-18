// Match MLX's wide-row FP32 RMS accumulation order, including its second
// SIMD reduction. Normalize, apply weights and modulate with BF16 rounding.
const uint row = threadgroup_position_in_grid.x;
const uint t = thread_index_in_threadgroup;
const uint sel = min(uint(ids[row]), uint(scale_shape[0] - 1));
threadgroup float energy[32];
float total = 0.f;
for (uint off = 4*t; off < W; off += 4096) {
    float4 values = float4(*reinterpret_cast<const device bfloat4*>(x + row*W + off));
    for (int i = 0; i < 4; ++i) total += values[i] * values[i];
}
total = simd_sum(total);
if (t % 32 == 0) energy[t/32] = total;
threadgroup_barrier(mem_flags::mem_threadgroup);
float s = simd_sum(energy[t%32]);
float r = metal::precise::rsqrt(s / float(W) + 1.e-5f);
for (uint off = 4*t; off < W; off += 4096) {
    bfloat4 prev = *reinterpret_cast<const device bfloat4*>(x + row*W + off);
    bfloat4 w = *reinterpret_cast<const device bfloat4*>(weight + off);
    bfloat4 shift4 = *reinterpret_cast<const device bfloat4*>(shift + sel*W + off);
    bfloat4 scale4 = *reinterpret_cast<const device bfloat4*>(scale + sel*W + off);
    bfloat4 norm = bfloat4(float4(prev) * r) * w;
    volatile bfloat4 product = norm * bfloat4(float4(scale4) + 1.f);
    *reinterpret_cast<device bfloat4*>(out + row*W + off) = product + shift4;
}
