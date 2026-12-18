#include <metal_stdlib>
using namespace metal;

// Round binary32 to finite E4M3 with ties to even. Subnormals have step 2^-9.
kernel void pack_e4m3(device uchar *dst, device const float *src,
                      uint i [[thread_position_in_grid]]) {
    uint word = as_type<uint>(src[i]);
    uint sign = (word >> 24) & 128;
    uint mag = word & 0x7fffffffu;
    uint code;
    if (mag > as_type<uint>(464.0f)) {
        code = mag > 0x7f800000u ? 127u : MP_E4_OVERFLOW;
    } else if (mag < as_type<uint>(0.015625f)) {
        code = uint(rint(as_type<float>(mag) * 512.0f));
    } else {
        uint base = mag >> 20;
        uint tail = mag & 0xfffffu;
        code = base - 120u * 8u + uint(tail > 0x80000u || (tail == 0x80000u && (base & 1u)));
    }
    dst[i] = uchar(sign | code);
}

kernel void unpack_e4m3(device float *dst, device const uchar *src,
                        uint i [[thread_position_in_grid]]) {
    uint code = src[i] & 127;
    uint sign = uint(src[i] & 128) << 24;
    uint mag = code == 127 ? 0x7fc00000u :
               code < 8 ? as_type<uint>(float(code) / 512.0f) :
               (code + 120u * 8u) << 20;
    dst[i] = as_type<float>(sign | mag);
}

// E5M2. Preserve the input sign, including signed zeros and NaNs.
// Round binary32 directly, without a double rounding through binary16.
kernel void pack_e5m2(device uchar *dst, device const float *src,
                      uint i [[thread_position_in_grid]]) {
    uint word = as_type<uint>(src[i]);
    uint mag = word & 0x7fffffffu;
    uint code;
    if (mag > 0x7f800000u) {
        code = 127;
    } else if (mag >= as_type<uint>(61440.0f)) {
        code = 124;
    } else if (mag < as_type<uint>(0x1p-14f)) {
        code = uint(rint(as_type<float>(mag) * 65536.0f));
    } else {
        uint base = mag >> 21;
        uint tail = mag & 0x1fffffu;
        code = base - 112u * 4u + uint(tail > 0x100000u || (tail == 0x100000u && (base & 1u)));
    }
    dst[i] = uchar(((word >> 24) & 128u) | code);
}

kernel void unpack_e5m2(device float *dst, device const uchar *src,
                        uint i [[thread_position_in_grid]]) {
    uint code = src[i] & 127;
    uint sign = uint(src[i] & 128) << 24;
    uint mag = code >= 124 ? (code == 124 ? 0x7f800000u : 0x7fc00000u) :
               code < 4 ? as_type<uint>(float(code) / 65536.0f) :
               (code + 112u * 4u) << 21;
    dst[i] = as_type<float>(sign | mag);
}
