// Runs the text of kernel_mp_muse_inputs and kernel_mp_muse_matmul on the CPU: threads take the part of one threadgroup,
// plain loops take the part of the matrix unit. Checks indexing, code order, scales and barriers, not speed.
// With APART defined it runs the kernels of build_t_muse_apart instead, and the plain flat product for comparison.
// KERNEL_FILE is the kernel text. Prints one line per kernel and shape, fails when an error is above 1% of the rms output.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <thread>
#include <type_traits>
#include <vector>
#include "t_barrier.h"
typedef __fp16 half;
typedef unsigned char uchar;
typedef unsigned short ushort_t;
#define ushort ushort_t
#define uint unsigned
typedef unsigned long ulong_t;
#define ulong ulong_t
template<class T, int N> struct vec;
template<class T> struct vec<T, 2> { T x, y; vec() {} vec(T a) : x(a), y(a) {} vec(T a, T b) : x(a), y(b) {}
    template<class U> explicit vec(vec<U, 2> o) : x(T(o.x)), y(T(o.y)) {} T & operator[](int i) { return i ? y : x; } T operator[](int i) const { return i ? y : x; } };
template<class T> struct vec<T, 4> { T x, y, z, w; vec() {} vec(T a) : x(a), y(a), z(a), w(a) {} vec(T a, T b, T c, T d) : x(a), y(b), z(c), w(d) {}
    template<class U> explicit vec(vec<U, 4> o) : x(T(o.x)), y(T(o.y)), z(T(o.z)), w(T(o.w)) {} T & operator[](int i) { return (&x)[i]; } T operator[](int i) const { return (&x)[i]; } };
template<class T> struct plain { using type = T; };
#define OP(op) template<class T, int N> vec<T, N> operator op(vec<T, N> a, vec<T, N> b) { for (int i = 0; i < N; ++i) a[i] = T(a[i] op b[i]); return a; } \
    template<class T, int N> vec<T, N> operator op(vec<T, N> a, typename plain<T>::type b) { for (int i = 0; i < N; ++i) a[i] = T(a[i] op b); return a; }
OP(+) OP(-) OP(*) OP(/) OP(&) OP(>>) OP(^)
template<class T, int N> vec<T, N> & operator+=(vec<T, N> & a, vec<T, N> b) { return a = a + b; }
#define EACH(name, code) template<class T, int N> vec<T, N> name(vec<T, N> a) { for (int i = 0; i < N; ++i) { T v = a[i]; a[i] = T(code); } return a; }
EACH(abs, std::fabs(v)) EACH(rint, std::rint(v))
template<int N> vec<float, N> clamp(vec<float, N> a, float lo, float hi) { for (int i = 0; i < N; ++i) a[i] = std::clamp(a[i], lo, hi); return a; }
template<int N> vec<float, N> max(vec<float, N> a, vec<float, N> b) { for (int i = 0; i < N; ++i) a[i] = std::max(a[i], b[i]); return a; }
static float max(float a, float b) { return std::max(a, b); }
static int min(int a, int b) { return std::min(a, b); }
static float clamp(float v, float lo, float hi) { return std::clamp(v, lo, hi); }
using std::floor; using std::log2; using std::sqrt; using std::rint; using std::fabs;
template<class A, class B> A as_type(B b) { static_assert(sizeof(A) == sizeof(B)); A a; std::memcpy((void *) &a, &b, sizeof(a)); return a; }
typedef vec<float, 2> float2; typedef vec<float, 4> float4; typedef vec<half, 2> half2; typedef vec<uchar, 2> uchar2; typedef vec<int8_t, 2> char2;
typedef vec<int8_t, 4> char4; typedef vec<uchar, 4> uchar4; typedef vec<unsigned, 4> uint4; typedef vec<unsigned, 2> uint2; typedef vec<ushort_t, 4> ushort4;
typedef std::atomic<unsigned> atomic_uint; using std::memory_order_relaxed; using std::atomic_store_explicit; using std::atomic_load_explicit; using std::atomic_fetch_add_explicit;
#define constant const
#define device
#define threadgroup
#define kernel static
#define FOR_UNROLL(x) for (x)
using std::array;
struct block_q4_K { half d, dmin; uint8_t scales[12], qs[128]; };
struct mp_int8_args { int K, M, N, unused; };

static std::unique_ptr<Barrier> all;
struct Simd { Barrier wait{32}; float f[32]; unsigned u[32]; };
static thread_local Simd * simd;
static thread_local int me;
enum mem_flags { mem_threadgroup = 1, mem_device = 2 };
static mem_flags operator|(mem_flags a, mem_flags b) { return mem_flags(int(a) | int(b)); }
static void threadgroup_barrier(mem_flags) { all->arrive_and_wait(); }
static float simd_max(float x) { auto & s = *simd; s.f[me%32] = x; s.wait.arrive_and_wait(); const float r = *std::max_element(s.f, s.f + 32); s.wait.arrive_and_wait(); return r; }
static float simd_sum(float x) { auto & s = *simd; s.f[me%32] = x; s.wait.arrive_and_wait(); float r = 0; for (float y : s.f) r += y; s.wait.arrive_and_wait(); return r; }
static unsigned simd_gather(unsigned x, int kind) { auto & s = *simd; s.u[me%32] = x; s.wait.arrive_and_wait(); unsigned r = 0;
    for (int i = 0; i < (kind == 2 ? me%32 : 32); ++i) r = kind == 0 ? r | s.u[i] : r + s.u[i]; s.wait.arrive_and_wait(); return r; }
static unsigned simd_or(unsigned x) { return simd_gather(x, 0); }
static unsigned simd_sum(unsigned x) { return simd_gather(x, 1); }
static unsigned simd_prefix_exclusive_sum(unsigned x) { return simd_gather(x, 2); }
static unsigned simd_shuffle_xor(unsigned x, int k) { auto & s = *simd; s.u[me%32] = x; s.wait.arrive_and_wait(); const unsigned r = s.u[me%32 ^ k]; s.wait.arrive_and_wait(); return r; }

template<class T, int N> struct dextents { std::array<int, 2> n; dextents(int a, int b) : n{a, b} {} };
struct uint4b_format {};
struct tensor_inline {};
template<class T, class...> struct tensor { T * p; std::array<int, 2> n, s;
    tensor(T * p, dextents<int, 2> e) : p(p), n(e.n), s{1, e.n[0]} {}
    tensor(T * p, dextents<int, 2> e, std::array<int, 2> s) : p(p), n(e.n), s(s) {}
    double at(int x, int y) const { return p[long(x)*s[0] + long(y)*s[1]]; } };
// Four bits per element, the low half of a byte first. Strides count elements.
template<> struct tensor<uint4b_format, dextents<int, 2>, tensor_inline> { const uchar * p; std::array<int, 2> n, s;
    tensor(uchar * p, dextents<int, 2> e, std::array<int, 2> s) : p(p), n(e.n), s(s) {}
    double at(int x, int y) const { const long i = long(x)*s[0] + long(y)*s[1]; return p[i/2] >> (i%2*4) & 15; } };
template<class C, int R, int W> struct Mine { C v[R*W/128];
    int get_capacity() const { return R*W/128; }
    bool is_valid_element(int) const { return true; }
    std::array<int, 2> get_multidimensional_index(int i) const { const int j = me + i*128; return {j%W, j/W}; }
    C & operator[](int i) { return v[i]; } };
namespace mpp::tensor_ops {
    struct matmul2d_descriptor { enum class mode { multiply, multiply_accumulate }; int r, w, k; bool left, right, relaxed; mode m;
        constexpr matmul2d_descriptor(int r, int w, int k, bool left, bool right, bool relaxed, mode m) : r(r), w(w), k(k), left(left), right(right), relaxed(relaxed), m(m) {} };
    template<matmul2d_descriptor D, int G> struct matmul2d {
        template<class A, class B, class C> Mine<C, D.r, D.w> get_destination_cooperative_tensor() { return {}; }
        template<class A, class B, class C> void run(A & a, B & b, Mine<C, D.r, D.w> & o) {
            for (int i = 0; i < o.get_capacity(); ++i) { auto at = o.get_multidimensional_index(i); double s = 0; if (at[1] < a.n[1]) for (int k = 0; k < D.k; ++k) s += a.at(k, at[1])*b.at(k, at[0]); o.v[i] = C(s) + (D.m == matmul2d_descriptor::mode::multiply_accumulate ? o.v[i] : C(0)); } } };
}
template<int G> constexpr int execution_simdgroups = G;
#include KERNEL_FILE

template<class F> static void team(int size, F f) {
    std::vector<std::unique_ptr<Simd>> groups;
    for (int i = 0; i < size/32; ++i) groups.push_back(std::make_unique<Simd>());
    all = std::make_unique<Barrier>(size);
    std::vector<std::thread> t;
    for (int i = 0; i < size; ++i) t.emplace_back([&, i] { me = i; simd = groups[i/32].get(); f(i); });
    for (auto & x : t) x.join();
}
#ifdef APART
// Inputs like Muse's: a few columns are large for all tokens, a few single values move. MOST columns are taken out.
// Prints the error of plain flat and of the new kernels, and checks the list against a plain count.
// ONE: the same columns for all tokens, as in museApartAll.
static bool apart(int K, int M, int N, int MOST, double limit, bool ONE = false) {
    std::mt19937 rng(K + N + MOST);
    std::normal_distribution<float> normal;
    const int B = K/256, tiles = (N + 127)/128;
    std::vector<block_q4_K> w(size_t(M)*B);
    std::vector<float> x(size_t(N)*K), out(size_t(N)*M, NAN), scales(M), sizes(N);
    for (auto & b : w) {
        b.d = 0.002f*(1 + 0.4f*std::fabs(normal(rng))); b.dmin = b.d*(7.5f + 1.5f*normal(rng));
        for (int j = 0; j < 12; ++j) b.scales[j] = j < 8 ? 1 : 17;
        for (auto & v : b.qs) v = rng();
    }
    // Token 0 is empty, token 1 is 1,000 times as large as the others.
    for (int n = 0; n < N; ++n) for (int k = 0; k < K; ++k) x[size_t(n)*K + k] = n ? normal(rng)*(k%509 == 3 ? 60 : 1)*(n == 1 ? 1000 : 1) : 0;
    for (int n = 2; n < N; n += 3) x[size_t(n)*K + (ONE ? rng()%16*37 : rng()%K)] = 90;
    if (ONE) for (int n = 128; n < N; ++n) x[size_t(n)*K + 600] = 70;       // large only after the first tile
    const mp_int8_args a = {K, M, N, MOST};
    std::vector<ushort> classes(size_t(tiles)*K);
    std::vector<unsigned> bits(size_t(tiles)*K/32), list(size_t(tiles)*MOST);
    std::vector<char2> codes(size_t(N)*K/2);
    std::vector<half> large(size_t(N)*MOST);
    std::vector<float2> steps(N);
    std::vector<atomic_uint> counts(512);
    auto each = [&](int count, auto f) { team(32, [&](int i) { for (int n = 0; n < count; ++n) { f(unsigned(n), ushort(i)); all->arrive_and_wait(); } }); };
    for (int m = 0; m < M; ++m) kernel_mp_flat_rows<1>(a, w.data(), scales.data(), m);
    each(N, [&](unsigned n, ushort i) { kernel_mp_apart_sizes(a, x.data(), sizes.data(), n, i); });
    each(tiles*B, [&](unsigned n, ushort i) { kernel_mp_apart_peaks(a, x.data(), sizes.data(), classes.data(), uint2(n%B, n/B), i); });
    if (ONE) each(B, [&](unsigned n, ushort i) { kernel_mp_apart_join(a, classes.data(), n, i); });
    const int lists = ONE ? 1 : tiles;
    each(lists, [&](unsigned n, ushort i) { kernel_mp_apart_pick(a, classes.data(), bits.data(), list.data(), counts.data(), n, i); });
    each(N, [&](unsigned n, ushort i) { (ONE ? kernel_mp_apart_inputs_all : kernel_mp_apart_inputs)(a, x.data(), bits.data(), list.data(), codes.data(), large.data(), steps.data(), n, i); });
    size_t picked = 0;
    for (int t = 0; t < lists; ++t) {
        std::vector<bool> in(K);
        unsigned block = 0; int used = 0;
        for (int i = 0; i < MOST; ++i) {
            const unsigned p = list[size_t(t)*MOST + i];
            if (p == MP_APART_NONE) continue;
            if (p >= unsigned(K) || i != used || p/256 < block || in[MP_APART_COLUMN(p)]) { puts("bad list"); return false; }
            in[MP_APART_COLUMN(p)] = true; block = p/256; ++used;
        }
        int low = 0, high = 512;            // every picked column has a higher class than every other
        for (int k = 0; k < K; ++k) {
            if ((bits[size_t(t)*(K/32) + k/32] >> k%32 & 1) != in[k]) { puts("bits and list differ"); return false; }
            const int c = classes[size_t(t)*K + k];
            in[k] ? high = std::min(high, c) : low = std::max(low, c);
        }
        if (low >= high) { puts("a larger column was left"); return false; }
        for (int k = 3; k < K; k += 509) if (!in[k]) { puts("a large column was left"); return false; }
        picked += used;
    }
    std::vector<char4> wide(4096);
    std::vector<int8_t> weights(size_t(ONE ? M : 64)*MOST, 99);
    if (ONE) each(M, [&](unsigned n, ushort i) { kernel_mp_apart_weights(a, w.data(), list.data(), scales.data(), (char *) weights.data(), n, i); });
    team(128, [&](int i) { for (unsigned r = 0; r < unsigned(M/64); ++r) for (unsigned c = 0; c < unsigned(tiles); ++c) {
        if (ONE) kernel_mp_apart_matmul_all(a, w.data(), (char *) codes.data(), large.data(), steps.data(), (char *) weights.data(), scales.data(), out.data(), wide.data(), uint2(c, r), i);
        else kernel_mp_apart_matmul(a, w.data(), (char *) codes.data(), large.data(), steps.data(), list.data(), scales.data(), out.data(), wide.data(), (char *) weights.data(), uint2(c, r), i); all->arrive_and_wait(); } });
    double error = 0, plain = 0, tokens = 0, worst = 0;
    for (int n = 0; n < N; ++n) {
        double e = 0, f = 0, total = 0, top = 0;
        for (int k = 0; k < K; ++k) top = std::max(top, double(std::fabs(x[size_t(n)*K + k])));
        for (int m = 0; m < M; ++m) {
            double s = 0, r = 0;
            for (int k = 0; k < K; ++k) { const auto & b = w[size_t(m)*B + k/256]; const int j = k%64, c = b.qs[k%256/64*32 + j%32] >> (j < 32 ? 0 : 4) & 15;
                const double v = double(b.d)*c - double(b.dmin); s += v*x[size_t(n)*K + k]; if (n) r += std::rint(v/scales[m])*scales[m]*std::rint(x[size_t(n)*K + k]/(top/127))*(top/127); }
            const double g = out[size_t(n)*M + m] - s; e += g*g; f += (r - s)*(r - s); total += s*s;
        }
        if (n == 0) { if (e != 0) { puts("an empty token gave something"); return false; } continue; }
        error += e/total; plain += f/total; worst = std::max(worst, e/total); ++tokens;
    }
    error = std::sqrt(error/tokens); plain = std::sqrt(plain/tokens); worst = std::sqrt(worst);
    printf("apart K %d M %d N %d: %.1f of %d columns for a tile, error %.2e, worst token %.2e, plain flat %.2e\n", K, M, N, double(picked)/lists, MOST, error, worst, plain);
    return error < limit && worst < 2*limit && error < plain/2;
}
#else
template<class T2, class T, class C, int KIND> static bool test(const char * name, int K, int M, int N, double limit) {
    std::mt19937 rng(K + N);
    std::normal_distribution<float> normal;
    const int B = K/256;
    std::vector<block_q4_K> w(size_t(M)*B);
    std::vector<float> x(size_t(N)*K), out(size_t(N)*M, NAN);
    for (auto & b : w) {
        b.d = 0.002f*(1 + 0.4f*std::fabs(normal(rng))); b.dmin = b.d*(7.5f + 1.5f*normal(rng));
        for (int j = 0; j < 12; ++j) b.scales[j] = j < 8 ? 1 : 17;
        for (auto & v : b.qs) v = rng();
    }
    for (size_t i = 0; i < x.size(); ++i) x[i] = i < 256 ? 0 : normal(rng)*(i%K % 511 == 3 ? 40 : 1);
    std::vector<T2> codes(size_t(N)*K/2);
    std::vector<float2> steps(size_t(N)*B);
    const mp_int8_args a = {K, M, N, 0};
    team(32, [&](int i) { for (int n = 0; n < N; ++n) { kernel_mp_muse_inputs<T2, KIND>(a, x.data(), codes.data(), steps.data(), n, i); all->arrive_and_wait(); } });
    std::vector<float4> rows(64);
    std::vector<char4> wide(4096);
    team(128, [&](int i) { for (unsigned r = 0; r < unsigned(M/64); ++r) for (unsigned c = 0; c < unsigned((N + 127)/128); ++c) {
        kernel_mp_muse_matmul<T, C, KIND>(a, (uchar *) w.data(), (T *) codes.data(), steps.data(), out.data(), rows.data(), wide.data(), uint2(c, r), i); all->arrive_and_wait(); } });
    double error = 0, total = 0;
    for (int n = 0; n < N; ++n) for (int m = 0; m < M; ++m) {
        double s = 0;
        for (int k = 0; k < K; ++k) { const auto & b = w[size_t(m)*B + k/256]; const int j = k%64, c = b.qs[k%256/64*32 + j%32] >> (j < 32 ? 0 : 4) & 15; s += (double(b.d)*c - double(b.dmin))*x[size_t(n)*K + k]; }
        const double e = out[size_t(n)*M + m] - s; error += e*e; total += s*s;
    }
    error = std::sqrt(error/total);
    printf("%s K %d M %d N %d: rms error %.2e of the rms output\n", name, K, M, N, error);
    return error < limit;
}
#endif
int main() { return RUN ? 0 : 1; }
