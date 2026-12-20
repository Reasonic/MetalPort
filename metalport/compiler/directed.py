"""Directed FP32 fused multiply-add for CUDA device functions.

Normalize the exact 48-bit product and 24-bit addend at bit 62. The low
guard bits suffice for cancellation when the exponents are close. For a
larger gap, retain one sticky bit so a tiny addend can still change the
directed result. Do not round the product separately.
"""

SOURCE = r"""
inline ulong mp_shr_jam(ulong x, uint d) {
    uint shift = min(d, 63u);
    ulong y = x >> shift;
    return y | ulong(x != (y << shift));
}
inline float mp_directed_fma(float a, float b, float c, uint mode) {
    // mode 0 truncates, 1 rounds down, 2 rounds up and 3 rounds to nearest even.
    uint x = as_type<uint>(a), y = as_type<uint>(b), z = as_type<uint>(c);
    uint ps = (x ^ y) & 0x80000000u, zs = z & 0x80000000u;
    x &= 0x7fffffffu;
    y &= 0x7fffffffu;
    z &= 0x7fffffffu;
    constexpr uint inf = 0x7f800000u;
    if (x > inf || y > inf || z > inf) return as_type<float>(0x7fc00000u);
    if (x == inf || y == inf) {
        if (!x || !y || (z == inf && ps != zs)) return as_type<float>(0x7fc00000u);
        return as_type<float>(ps | inf);
    }
    if (z == inf) return c;
    uint px = x >> 23, py = y >> 23, pz = z >> 23;
    ulong mx = (x & 0x7fffffu) | (px ? 0x800000u : 0u);
    ulong my = (y & 0x7fffffu) | (py ? 0x800000u : 0u);
    ulong mz = (z & 0x7fffffu) | (pz ? 0x800000u : 0u);
    ulong prod = mx * my;
    if (!prod && mz) return c;
    if (!prod) return as_type<float>(ps == zs ? ps : (mode == 1u ? 0x80000000u : 0u));
    uint dp = uint(clz(prod)) - 1u;
    int ep = int(max(px,1u) + max(py,1u)) - 300 + 62 - int(dp);
    prod <<= dp;
    int e = ep;
    if (mz) {
        uint dz = uint(clz(mz)) - 1u;
        int ez = int(max(pz,1u)) - 150 + 62 - int(dz);
        mz <<= dz;
        e = max(ep,ez);
        prod = mp_shr_jam(prod,uint(e-ep));
        mz = mp_shr_jam(mz,uint(e-ez));
    }
    uint sign = prod >= mz ? ps : zs;
    ulong sum = ps == zs ? prod + mz : max(prod,mz) - min(prod,mz);
    if (!sum) return as_type<float>(mode == 1u ? 0x80000000u : 0u);
    int top = 63 - int(clz(sum));
    int exponent = e - 62 + top;
    bool outward = sign ? mode == 1u : mode == 2u;
    if (exponent > 127) return as_type<float>(sign | (inf - uint(!outward && mode != 3u)));
    int shift = top - 23 + max(0,-126-exponent);
    ulong packed;
    if (shift <= 0) {
        packed = sum << uint(-shift);
    } else if (shift >= 64) {
        packed = ulong(outward);
    } else {
        packed = sum >> uint(shift);
        ulong remainder = sum - (packed << uint(shift));
        if (mode == 3u) {
            ulong half_ulp = 1ul << uint(shift - 1);
            packed += ulong(remainder > half_ulp || (remainder == half_ulp && (packed & 1ul)));
        } else {
            packed += ulong(outward && remainder != 0);
        }
    }
    uint result = (uint(max(0,exponent+126)) << 23) + uint(packed);
    return as_type<float>(sign | result);
}
inline float mp_mul_rn(float a, float b) {
    uint x = as_type<uint>(a), y = as_type<uint>(b);
    uint ex = (x >> 23) & 255u, ey = (y >> 23) & 255u;
    // Use native math when both inputs and the result are normal.
    if (ex && ey && ex < 255u && ey < 255u && ex+ey >= 128u && ex+ey <= 380u)
        return a * b;
    float zero = as_type<float>((x ^ y) & 0x80000000u);
    return mp_directed_fma(a, b, zero, 3u);
}
"""
