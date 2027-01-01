"""build_t_qwen4_check: the joined gate of the four streams. Its shader text runs here as C++, lane by lane, against a plain calculation."""
import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from validation.gguf import build_t_qwen4_check as check

BACKEND = os.environ.get("MP_TEST_BACKEND")

SHIM = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#define kernel
#define constant const
#define device
#define FOR_UNROLL for
typedef unsigned char uchar; typedef unsigned short ushort;
struct uint2 { uint32_t x, y; }; struct float2 { float x, y; }; typedef float2 packed_float2;
struct int4 { int v[4]; int4(int a, int b, int c, int d) : v{a, b, c, d} {} };
inline int4 operator+(int4 a, int4 b) { return int4(a.v[0]+b.v[0], a.v[1]+b.v[1], a.v[2]+b.v[2], a.v[3]+b.v[3]); }
inline int4 operator-(int4 a, int b) { return a + int4(-b, -b, -b, -b); }
struct float4 { float v[4]; float4() {} float4(float a, float b, float c, float d) : v{a, b, c, d} {} explicit float4(int4 a) : float4(a.v[0], a.v[1], a.v[2], a.v[3]) {} };
inline float4 operator*(float4 a, float4 b) { return float4(a.v[0]*b.v[0], a.v[1]*b.v[1], a.v[2]*b.v[2], a.v[3]*b.v[3]); }
inline float dot(float4 a, float4 b) { float s = 0; for (int i = 0; i < 4; ++i) s += a.v[i]*b.v[i]; return s; }
struct block_q6_K { uint8_t ql[128], qh[64]; int8_t scales[16]; __fp16 d; };
// The first pass over the lanes adds up what each call gives, the second hands out the sums.
static std::vector<float> sums; static size_t call; static bool adding;
static float simd_sum(float x) { if (sums.size() <= call) sums.push_back(0); if (adding) sums[call] += x; return sums[call++]; }
using std::exp; using std::fma;
@SHADER@
template<short M> double far() {
    std::mt19937 g(M); std::normal_distribution<float> n;
    const uint32_t width = 64, pitch = 272;
    std::vector<block_q6_K> w(4*width); std::vector<float> y(M*pitch), x(4*M*width), out(M*width);
    for (auto & k : w) { for (auto & q : k.ql) q = g(); for (auto & q : k.qh) q = g(); for (auto & s : k.scales) s = g(); k.d = 2e-5f; }
    for (auto & v : y) v = n(g); for (auto & v : x) v = n(g);
    const uint2 dims = {width, pitch}; const float scale = 0.25f; double worst = 0;
    for (uint32_t i = 0; i < width; ++i) {
        sums.clear();
        for (int pass = 0; pass < 2; ++pass) for (ushort lane = 0; lane < 32; ++lane) { adding = !pass; call = 0; kernel_mp_check_gate<M>(dims, w.data(), y.data(), x.data(), out.data(), scale, i, lane); }
        for (int m = 0; m < M; ++m) {
            double want = 0;
            for (int h = 0; h < 4; ++h) {
                const auto & k = w[h*width + i]; double s = 0;
                for (int at = 0; at < 256; ++at) {      // 128 values share 64 + 32 bytes: 32 with the low half of ql, 32 of the next ql, then the high halves
                    const int half = at/128, part = at%128/32, l = at%32;
                    const int low = (k.ql[half*64 + (part%2)*32 + l] >> (part/2*4)) & 15, high = (k.qh[half*32 + l] >> (2*part)) & 3;
                    s += double(float(k.d))*k.scales[at/16]*((low | high << 4) - 32)*y[m*pitch + at];
                }
                want += x[(4*m + h)*width + i]/(1 + std::exp(-s));
            }
            worst = std::max(worst, std::abs(want*scale - out[m*width + i]));
        }
    }
    return worst;
}
int main() { std::printf("%g %g %g\n", far<2>(), far<3>(), far<4>()); }
"""


@pytest.mark.skipif(not shutil.which("clang++"), reason="needs clang++")
def test_the_joined_gate_equals_a_plain_calculation(tmp_path):
    body = check.GATE_SHADER.split("typedef decltype(")[0]
    source = SHIM.replace("@SHADER@", body.replace("constant uint2 & dims", "const uint2 & dims"))
    source = re.sub(r" \[\[[a-z_]+(\(\d\))?\]\]", "", source)
    (tmp_path / "gate.cpp").write_text(source)
    subprocess.run(["clang++", "-std=c++17", "-O1", "-w", str(tmp_path / "gate.cpp"), "-o", str(tmp_path / "gate")], check=True)
    far = [float(x) for x in subprocess.run([str(tmp_path / "gate")], capture_output=True, text=True, check=True).stdout.split()]
    assert len(far) == 3 and max(far) < 2e-6, far


NET_SHIM = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#define kernel
#define constant const
#define device
#define FOR_UNROLL for
typedef unsigned char uchar; typedef unsigned short ushort; typedef uint32_t uint; typedef __fp16 half;
struct uint2 { uint x, y; };
template<class T, int N> struct vec { T v[N]; vec() {} explicit vec(T a) { for (T & x : v) x = a; } vec(T a, T b, T c, T d) : v{a, b, c, d} {}
    template<class S> explicit vec(vec<S, N> a) { for (int i = 0; i < N; ++i) v[i] = T(a.v[i]); } T operator[](int i) const { return v[i]; } T & operator[](int i) { return v[i]; }
    friend vec operator*(float a, vec b) { for (T & x : b.v) x = a*x; return b; }
    void operator+=(vec a) { for (int i = 0; i < N; ++i) v[i] += a.v[i]; } };
typedef vec<float, 4> float4; typedef vec<half, 4> half4; typedef vec<__fp16, 2> half2; typedef vec<uchar, 4> uchar4;
template<class T, int N> T dot(vec<T, N> a, vec<T, N> b) { T s = 0; for (int i = 0; i < N; ++i) s += T(a.v[i]*b.v[i]); return s; }
template<class T> T as_type(uint x) { T y; static_assert(sizeof y == 4); std::memcpy(&y, &x, 4); return y; }
static uint min(uint a, uint b) { return std::min(a, b); }
struct block_q5_K { __fp16 d, dmin; uint8_t scales[12], qh[32], qs[128]; };
static std::vector<float> sums; static size_t call; static bool adding;
static float simd_sum(float x) { if (sums.size() <= call) sums.push_back(0); if (adding) sums[call] += x; return sums[call++]; }
@SHADER@
template<short rows> double far() {
    std::mt19937 g(rows); std::normal_distribution<float> n;
    const int outputs = 8, pitch = 2064, leave = 11; double worst = 0;
    std::vector<block_q5_K> w(8*outputs); std::vector<float> x(rows*pitch), out(rows*leave, -7);
    for (auto & k : w) { for (auto & q : k.qs) q = g(); for (auto & q : k.qh) q = g(); for (auto & s : k.scales) s = g(); k.d = 1e-4f; k.dmin = 15e-4f; }
    for (auto & v : x) v = n(g);
    const uint2 dims = {uint(pitch/4), uint(leave)};
    for (uint i = 0; i < outputs/@OUTPUTS@; ++i) {
        sums.clear();
        for (int pass = 0; pass < 2; ++pass) for (ushort lane = 0; lane < 32; ++lane) { adding = !pass; call = 0; kernel_mp_check_net<rows>(dims, (const uint *) w.data(), (const float4 *) x.data(), out.data(), i, lane); }
    }
    for (int m = 0; m < rows; ++m) for (int o = 0; o < leave; ++o) {
        if (o >= outputs) { worst = std::max(worst, double(std::abs(out[m*leave + o] + 7))); continue; }
        double want = 0;
        for (int at = 0; at < 2048; ++at) {
            const auto & k = w[o*8 + at/256]; const int j = at%256/32, l = at%32; const uint8_t * s = k.scales;
            const int code = ((k.qs[j/2*32 + l] >> 4*(j%2)) & 15) | ((k.qh[l] >> j) & 1) << 4;
            const int scale = j < 4 ? s[j] & 63 : (s[4 + j] & 15) | (s[j - 4] >> 6) << 4, least = j < 4 ? s[4 + j] & 63 : s[4 + j] >> 4 | (s[j] >> 6) << 4;
            want += (double(k.d)*scale*code - double(k.dmin)*least)*x[m*pitch + at];
        }
        worst = std::max(worst, std::abs(want - out[m*leave + o]));
    }
    return worst;
}
int main() { std::printf("%g %g\n", far<2>(), far<3>()); }
"""


@pytest.mark.skipif(not shutil.which("clang++") or os.uname().machine != "arm64", reason="needs clang++ with 16-bit numbers")
def test_the_matrix_before_the_delta_net_equals_a_plain_calculation(tmp_path):
    source = NET_SHIM.replace("@SHADER@", check.NET_SHADER.split("typedef decltype(")[0]).replace("@OUTPUTS@", str(check.NET_OUTPUTS))
    source = re.sub(r" \[\[[a-z_]+(\(\d\))?\]\]", "", source)
    (tmp_path / "net.cpp").write_text(source)
    subprocess.run(["clang++", "-std=c++17", "-O1", "-w", str(tmp_path / "net.cpp"), "-o", str(tmp_path / "net")], check=True)
    far = [float(x) for x in subprocess.run([str(tmp_path / "net")], capture_output=True, text=True, check=True).stdout.split()]
    print(far)
    assert len(far) == 2 and max(far) < 2e-5, far


def test_the_matrix_before_the_delta_net_keeps_to_its_limits():
    host, shader = check.NET_HOST, check.NET_SHADER
    assert "T < 2 || T > 3" in host and "T != ctx->mp_verify_width" in host and 'std::strstr(no, "NET2")' in host
    assert all(f'"kernel_mp_check_net_{m}"' in shader and f'"kernel_mp_check_net_{m}"' in host for m in check.NET_ROWS)
    assert "@" not in host + shader and "FOR_UNROLL (short i" not in shader and "FOR_UNROLL (short n" not in shader


def test_the_switches_do_not_turn_off_other_parts():
    """MP_M2_NO is searched as text: MP_M2_NO=PAIRROWS would also turn off PAIR and ROWS."""
    others, mine = set(), {"STREAMGATE", "NET2", "EXPERTS", "STREAMMIX"}
    for path in Path(check.__file__).parent.glob("build_*.py"):
        text = path.read_text()
        others |= set(re.findall(r'mp_m2_part\([^"\n]*"([A-Z0-9]+)"', text)) | set(re.findall(r'strstr\(\w+, \\?"([A-Z0-9]+)\\?"', text))
    assert mine <= others and {"ROWS", "PAIR", "CHUNKS"} <= others
    assert not [(a, b) for a in mine for b in others if a != b and (a in b or b in a)]


def test_rows_and_switch():
    plan = check.GATE_PLAN
    assert "T < 2 || T > 4" in plan and 'std::strstr(no, "STREAMGATE")' in plan
    assert [f"kernel_mp_check_gate_{m}" in check.GATE_SHADER for m in (1, 2, 3, 4, 5)] == [False, True, True, True, False]
    assert "MP_X_" not in Path(check.__file__).read_text()


@pytest.mark.skipif(not BACKEND, reason="needs a built backend")
def test_only_the_fast_library_has_the_kernels():
    for mode, there in (("fast", True), ("packed", False)):
        assert (b"kernel_mp_check_gate" in (Path(BACKEND) / mode / "libggml-metal.1.2.0.dylib").read_bytes()) == there


@pytest.mark.parametrize("chip, env, want", [
    ("M4 Max", {}, {}), ("M5", {}, {"MP_M2_NO": "NET2", "MP_DRAFT_TREE": "1", "MP_DRAFT_REPEAT": "0"}), ("M5", {"MP_M2_NO": "", "MP_DRAFT_TREE": "2", "MP_DRAFT_REPEAT": "1"}, {}),
    ("M5 Max", {}, {"MP_M2_NO": "STREAMGATE,EXPERTS,NET2,HALF", "MP_DRAFT_TREE": "1", "MP_DRAFT_REPEAT": "0"}), ("M2", {}, {"MP_M2_NO": "STREAMGATE,EXPERTS,NET2,HALF", "MP_DRAFT_TREE": "1", "MP_DRAFT_REPEAT": "0"}),
    ("M2", {"MP_M2_NO": ""}, {"MP_DRAFT_TREE": "1", "MP_DRAFT_REPEAT": "0"})])
def test_parts_of_fast_mode_run_only_on_the_chips_where_they_were_measured(monkeypatch, chip, env, want):
    from metalport.gguf import engine
    monkeypatch.setattr(engine, "_chip", lambda: ["Apple", *chip.split()])
    assert engine._limits(b"..STREAMGATE..", env) == want and engine._limits(b"an exact library", env) == {}


@pytest.mark.parametrize("library", [b"..FRONT..", b"..FRONT..STREAMGATE.."], ids=["exact", "fast"])
def test_an_m4_max_joins_no_convolution_with_norms_in_either_mode(monkeypatch, library):
    """It writes 0.4% slower with FRONT. An M5 reads 1.3% faster with it and keeps it in both modes. A library without the part gets no switch, and a user's own choice stays."""
    from metalport.gguf import engine
    monkeypatch.setattr(engine, "_chip", lambda: ["Apple", "M4", "Max"])
    assert engine._limits(library, {}) == {"MP_M2_NO": "FRONT"} and engine._limits(library, {"MP_M2_NO": ""}) == {} and engine._limits(b"..STREAMGATE..", {}) == {}
    env = engine._limits(library, {})
    assert {**env, **engine._without_graphs(env)}["MP_M2_NO"] == "FRONT,GRAPHS"
    monkeypatch.setattr(engine, "_chip", lambda: ["Apple", "M5"])
    assert "FRONT" not in engine._limits(library, {}).get("MP_M2_NO", "")


def test_our_own_settings_turn_off_nothing_that_an_m2_uses(monkeypatch):
    """MP_M2_NO is searched as text. The gate's first name, GATEROWS, held ROWS, a part for one row that is on by itself on an M2 only."""
    import re
    from metalport.gguf import engine
    parts = {name for path in Path(check.__file__).parent.glob("build_*.py") for name in re.findall(r'mp_m2_part\([^"\n]*"([A-Z0-9]{3,})"', path.read_text())}
    assert {"ROWS", "STEP", "PAIR", "CHUNKS"} <= parts
    for chip in ("M2", "M2 Pro", "M2 Max", "M2 Ultra"):
        monkeypatch.setattr(engine, "_chip", lambda: ["Apple", *chip.split()])
        env = engine._limits(b"..STREAMGATE..", {})
        env.update(engine._without_graphs(env))
        assert env["MP_M2_NO"] == "STREAMGATE,EXPERTS,NET2,HALF,GRAPHS" and not [name for name in parts if name in env["MP_M2_NO"]]
