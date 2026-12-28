// Runs the text of kernel_mp_muse_inputs and kernel_mp_muse_matmul on the CPU: threads take the part of one threadgroup,
// plain loops take the part of the matrix unit. Checks indexing, code order, scales and barriers, not speed.
// KERNEL_FILE is the kernel text. Prints one line per kernel and shape, fails when an error is above 1% of the rms output.
#include <algorithm>
#include <array>
#include <barrier>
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
OP(+) OP(-) OP(/) OP(&) OP(>>)
template<class T, int N> vec<T, N> & operator+=(vec<T, N> & a, vec<T, N> b) { return a = a + b; }
#define EACH(name, code) template<class T, int N> vec<T, N> name(vec<T, N> a) { for (int i = 0; i < N; ++i) { T v = a[i]; a[i] = T(code); } return a; }
EACH(abs, std::fabs(v)) EACH(rint, std::rint(v))
template<int N> vec<float, N> clamp(vec<float, N> a, float lo, float hi) { for (int i = 0; i < N; ++i) a[i] = std::clamp(a[i], lo, hi); return a; }
template<int N> vec<float, N> max(vec<float, N> a, vec<float, N> b) { for (int i = 0; i < N; ++i) a[i] = std::max(a[i], b[i]); return a; }
static float max(float a, float b) { return std::max(a, b); }
template<class A, class B> A as_type(B b) { static_assert(sizeof(A) == sizeof(B)); A a; std::memcpy((void *) &a, &b, sizeof(a)); return a; }
typedef vec<float, 2> float2; typedef vec<float, 4> float4; typedef vec<half, 2> half2; typedef vec<uchar, 2> uchar2; typedef vec<int8_t, 2> char2;
typedef vec<int8_t, 4> char4; typedef vec<uchar, 4> uchar4; typedef vec<unsigned, 4> uint4; typedef vec<unsigned, 2> uint2;
#define constant const
#define device
#define threadgroup
#define kernel static
#define FOR_UNROLL(x) for (x)
using std::array;
struct block_q4_K { half d, dmin; uint8_t scales[12], qs[128]; };
struct mp_int8_args { int K, M, N, zero; };

static std::unique_ptr<std::barrier<>> all;
struct Simd { std::barrier<> wait{32}; float f[32]; unsigned u[32]; };
static thread_local Simd * simd;
static thread_local int me;
enum class mem_flags { mem_threadgroup };
static void threadgroup_barrier(mem_flags) { all->arrive_and_wait(); }
static float simd_max(float x) { auto & s = *simd; s.f[me%32] = x; s.wait.arrive_and_wait(); const float r = *std::max_element(s.f, s.f + 32); s.wait.arrive_and_wait(); return r; }
static float simd_sum(float x) { auto & s = *simd; s.f[me%32] = x; s.wait.arrive_and_wait(); float r = 0; for (float y : s.f) r += y; s.wait.arrive_and_wait(); return r; }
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
    C operator[](int i) const { return v[i]; } };
namespace mpp::tensor_ops {
    struct matmul2d_descriptor { enum class mode { multiply, multiply_accumulate }; int r, w, k; bool left, right, relaxed; mode m;
        constexpr matmul2d_descriptor(int r, int w, int k, bool left, bool right, bool relaxed, mode m) : r(r), w(w), k(k), left(left), right(right), relaxed(relaxed), m(m) {} };
    template<matmul2d_descriptor D, int G> struct matmul2d {
        template<class A, class B, class C> Mine<C, D.r, D.w> get_destination_cooperative_tensor() { return {}; }
        template<class A, class B, class C> void run(A & a, B & b, Mine<C, D.r, D.w> & o) {
            for (int i = 0; i < o.get_capacity(); ++i) { auto at = o.get_multidimensional_index(i); double s = 0; if (at[1] < a.n[1]) for (int k = 0; k < D.k; ++k) s += a.at(k, at[1])*b.at(k, at[0]); o.v[i] = C(s); } } };
}
template<int G> constexpr int execution_simdgroups = G;
#include KERNEL_FILE

template<class F> static void team(int size, F f) {
    std::vector<std::unique_ptr<Simd>> groups;
    for (int i = 0; i < size/32; ++i) groups.push_back(std::make_unique<Simd>());
    all = std::make_unique<std::barrier<>>(size);
    std::vector<std::thread> t;
    for (int i = 0; i < size; ++i) t.emplace_back([&, i] { me = i; simd = groups[i/32].get(); f(i); });
    for (auto & x : t) x.join();
}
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
int main() { return RUN ? 0 : 1; }
