"""build_t_qwen4_experts: experts of 2 to 8 rows. The shader text runs here as C++, lane by lane, against a plain calculation."""
import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from validation.gguf import build_t_qwen4_experts as experts

BACKEND = os.environ.get("MP_TEST_BACKEND")

SHIM = r"""
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <type_traits>
#include <vector>
#define kernel
#define constant const
#define device
#define thread
#define FOR_UNROLL for
typedef unsigned char uchar; typedef unsigned short ushort; typedef unsigned uint; typedef unsigned long ulong; typedef __fp16 half;
#define V(T, N) typedef T T##N __attribute__((ext_vector_type(N)));
V(float, 2) V(float, 4) V(half, 2) V(half, 4) V(uint, 2) V(uint, 3) V(uint, 4) V(ushort, 2) V(uchar, 4) V(char, 2)
template<class T, class A, class... B> T make(A a, B... b) {
    if constexpr (sizeof...(B)) { T r; int i = 0; r[i++] = a; ((r[i++] = b), ...); return r; }
    else if constexpr (std::is_arithmetic_v<A> || std::is_same_v<A, half>) return T(std::decay_t<decltype(T()[0])>(a));
    else return __builtin_convertvector(a, T);
}
template<class T, class A> T as_type(A a) { static_assert(sizeof(T) == sizeof(A)); T r; memcpy(&r, &a, sizeof r); return r; }
template<class T> float dot(T a, T b) { float s = 0; for (int i = 0; i < int(sizeof(T)/sizeof(a[0])); ++i) s += a[i]*b[i]; return s; }
template<class T> T fma(T a, T b, T c) { return a*b + c; }
inline float clamp(float v, float a, float b) { return v < a ? a : v > b ? b : v; }
template<class T> T select(T a, T b, bool c) { return c ? b : a; }
inline int ctz(uint x) { return std::countr_zero(x); } inline int popcount(uint x) { return std::popcount(x); }
using std::exp;
// A lane stops at the first exchange whose values are not all there yet, and starts again when they are.
struct Stop {}; struct Exchange { char value[32][8]; };
static std::vector<Exchange> seen; static size_t call; static int self;
template<class T> const Exchange & give(T v) {
    if (call == seen.size()) { static Exchange next; memcpy(next.value[self], &v, sizeof v); if (self == 31) seen.push_back(next); throw Stop(); }
    return seen[call++];
}
template<class T> T simd_sum(T v) { const auto & x = give(v); T s, t; memcpy(&s, x.value[0], sizeof s); for (int i = 1; i < 32; ++i) { memcpy(&t, x.value[i], sizeof t); s += t; } return s; }
template<class T> T simd_shuffle_xor(T v, ushort n) { const int me = self; const auto & x = give(v); memcpy(&v, x.value[me ^ n], sizeof v); return v; }
template<class F> void group(F f) {
    seen.clear();
    for (bool again = true; again;) { again = false; const auto known = seen; for (self = 0; self < 32; ++self) { call = 0; try { f(ushort(self)); } catch (Stop) { again = true; } } }
}
@SHADER@
static std::mt19937 g(7);
static const int codes[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
static double iq4(const char * row, const float * x) {
    double s = 0;
    for (int c = 0; c < 2048; ++c) {
        const uchar * b = (const uchar *) row + c/256*136; const int j = c%256/32, at = c%32; half d; ushort high; memcpy(&d, b, 2); memcpy(&high, b + 2, 2);
        const int scale = (((b[4 + j/2] >> (4*(j%2))) & 15) | (((high >> (2*j)) & 3) << 4)) - 32, byte = b[8 + 16*j + at%16];
        s += double(d)*scale*codes[at < 16 ? byte & 15 : byte >> 4]*x[c];
    }
    return s;
}
static double q4(const char * row, const half * x) {
    double s = 0;
    for (int c = 0; c < 512; ++c) {
        const uchar * b = (const uchar *) row + c/256*144, * k = b + 4; const int j = c%256/32, at = c%64; half d, m; memcpy(&d, b, 2); memcpy(&m, b + 2, 2);
        const int scale = j < 4 ? k[j] & 63 : (k[j + 4] & 15) | ((k[j - 4] >> 6) << 4), least = j < 4 ? k[j + 4] & 63 : (k[j + 4] >> 4) | ((k[j] >> 6) << 4);
        const int byte = b[16 + c%256/64*32 + at%32];
        s += (double(d)*scale*(at < 32 ? byte & 15 : byte >> 4) - double(m)*least)*x[c];
    }
    return s;
}
int main() {
    const int E = 5, stride = 11; std::normal_distribution<float> n; double off[2] = {0, 0}, all[2] = {0, 0}; auto note = [&](int k, double want, double got) { off[k] += (want - got)*(want - got); all[k] += want*want; }; std::set<int> users;
    std::vector<ulong> gate(E*512*1088/8), up(gate.size()); std::vector<uint4> down(E*2048*288/16);
    for (auto * w : {&gate, &up}) { for (auto & v : *w) v = (ulong(g()) << 32) | g(); for (size_t i = 0; i < w->size(); i += 17) { const half d = 2e-5f*(1 + g()%3); memcpy(&(*w)[i], &d, 2); } }
    for (auto & v : down) v = make<uint4>(g(), g(), g(), g()); for (size_t i = 0; i < down.size(); i += 9) { const half2 d = make<half2>(1e-4f*(1 + g()%3), 1e-3f); memcpy(&down[i], &d, 4); }
    for (int rows = 2; rows <= 8; ++rows) {
        const uint places = 8*rows; const uint2 dims = make<uint2>(places, stride);
        std::vector<int> ids(stride*rows, 1 << 20); std::vector<float4> x(512*rows); std::vector<half4> mid(128*places + 1, make<half4>(-77)), hidden(128*places); std::vector<float> out(2048*places + 1, -77);
        // The kernels keep the values in between divided by KEEP.
        // Every number of rows per expert from 1 to all: expert 4 has one, and one place has none at all.
        int count[E] = {}; for (uint p = 0; p < places; ++p) { int & e = ids[p/8*stride + p%8]; e = p == 9 ? -1 : p == 3 ? 4 : std::countr_zero(uint(g()) | 8u); if (e >= 0) ++count[e]; } for (int c : count) users.insert(c);
        for (auto & v : x) v = make<float4>(n(g), n(g), n(g), n(g)); for (auto & v : hidden) v = make<half4>(n(g), n(g), n(g), n(g));
        for (uint p = 0; p < places; ++p) {
            for (uint t : {0, 127}) group([&](ushort lane) { kernel_mp_few_glu(dims, (char *) gate.data(), (char *) up.data(), x.data(), (half *) mid.data(), ids.data(), make<uint3>(t, p, 0), lane); });
            for (uint t : {0, 255}) group([&](ushort lane) { kernel_mp_few_down(dims, (char *) down.data(), hidden.data(), out.data(), ids.data(), make<uint3>(t, p, 0), lane); });
        }
        for (uint p = 0; p < places; ++p) {
            const int e = ids[p/8*stride + p%8]; const half * y = (const half *) mid.data() + p*512;
            for (int i = 0; i < 4; ++i) for (int r : {i, 511 - i}) {
                const float * in = (const float *) x.data() + p/8*2048; double want = -77;
                if (e >= 0) { const double a = iq4((char *) gate.data() + (e*512l + r)*1088, in), b = iq4((char *) up.data() + (e*512l + r)*1088, in); want = a/(1 + std::exp(-a))*b; }
                if (e < 0 ? y[r] != -77 : false) { puts("a place without an expert was written"); return 1; } if (e >= 0) note(0, want, KEEP*y[r]);
            }
            for (int i = 0; i < 8; ++i) for (int r : {i, 2047 - i}) {
                const double want = e < 0 ? -77 : q4((char *) down.data() + (e*2048l + r)*288, (half *) hidden.data() + p*512)*KEEP;
                if (e < 0 ? out[p*2048 + r] != -77 : false) { puts("a place without an expert was written"); return 1; } if (e >= 0) note(1, want, out[p*2048 + r]);
            }
            if (y[4] != -77 || out[p*2048 + 8] != -77) { puts("wrote outside its rows"); return 1; }
        }
        if (((half *) mid.data())[places*512] != -77 || out[places*2048] != -77) { puts("wrote behind the end"); return 1; }
    }
    {   // Inputs as large as allowed and the largest weights: the stored values stop at 272, and down stays finite even if all of them are there.
        const uint2 dims = make<uint2>(2, 8); const int ids[8] = {0, 1}; std::vector<float4> x(512, make<float4>(500)); std::vector<half4> mid(256); std::vector<float> out(4096, 0);
        for (int i = 0; i < 2*512*1088/8; i += 17) for (auto * w : {&gate, &up}) { const half d = 1; (*w)[i] = 0; memset(&(*w)[i], 0xff, 8); memcpy(&(*w)[i], &d, 2); memset(&(*w)[i + 1], 0xff, 128); }
        for (int i = 0; i < 2*2048*288/16; i += 9) { memset(&down[i], 0xff, 144); const half2 d = make<half2>(1, 0); memcpy(&down[i], &d, 4); }
        for (uint t = 0; t < 128; ++t) group([&](ushort lane) { kernel_mp_few_glu(dims, (char *) gate.data(), (char *) up.data(), x.data(), (half *) mid.data(), ids, make<uint3>(t, 0, 0), lane); });
        for (int i = 0; i < 512; ++i) if (((half *) mid.data())[i] != 272) { printf("stored %g\n", double(((half *) mid.data())[i])); return 1; }
        group([&](ushort lane) { kernel_mp_few_down(dims, (char *) down.data(), mid.data(), out.data(), ids, make<uint3>(0, 0, 0), lane); });
        for (int i = 0; i < 8; ++i) if (!std::isfinite(out[i]) || out[i] < 1e9) { printf("down gives %g\n", double(out[i])); return 1; }
    }
    for (int c : {1, 2, 3, 4, 5, 6, 7}) if (!users.count(c)) { printf("no expert with %d rows\n", c); return 1; }
    printf("%g %g\n", std::sqrt(off[0]/all[0]), std::sqrt(off[1]/all[1]));
}
"""


@pytest.mark.skipif(not shutil.which("clang++"), reason="needs clang++")
def test_the_kernels_equal_a_plain_calculation(tmp_path):
    text = re.sub(r" \[\[[a-z_]+(\(\d\))?\]\]", "", experts.shader()).replace("constant uint2 & dims", "const uint2 & dims")
    source = SHIM.replace("KEEP", str(experts.KEEP)).replace("@SHADER@", re.sub(r"(?<![\w<:])((?:float|half|uint|ushort|uchar|char)[234])\(", r"make<\1>(", text))
    (tmp_path / "few.cpp").write_text(source)
    done = subprocess.run(["clang++", "-std=c++20", "-O1", "-w", str(tmp_path / "few.cpp"), "-o", str(tmp_path / "few")], capture_output=True, text=True)
    assert not done.returncode, done.stderr[-4000:]
    done = subprocess.run([str(tmp_path / "few")], capture_output=True, text=True)
    assert not done.returncode, done.stdout
    far = [float(v) for v in done.stdout.split()]
    assert max(far) < 4e-4, far          # relative, over all values. Measured 3.4e-4. With codes 0 to 15 in down and sums of 16 products in gate/up it was 4.8e-4, and three times that on real text.


def test_rows_and_switch():
    assert 'std::strstr(no, "EXPERTS")' in experts.PLAN and "props->has_tensor ? 6 : 2" in experts.PLAN and "ids->ne[1] >= mp_few_least && ids->ne[1] <= 8" in experts.FITS and "return mp_few_least &&" in experts.FITS
    assert "@" not in experts.shader()


@pytest.mark.skipif(not BACKEND, reason="needs a built backend")
def test_only_the_fast_library_has_the_kernels():
    for mode, there in (("fast", True), ("packed", False)):
        assert (b"kernel_mp_few_glu" in (Path(BACKEND) / mode / "libggml-metal.1.2.0.dylib").read_bytes()) == there
