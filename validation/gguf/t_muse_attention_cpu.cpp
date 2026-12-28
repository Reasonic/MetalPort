// Runs the text of kernel_mp_shared_attention on the CPU: 256 threads take the part of one threadgroup, and plain loops
// take the part of the matrix unit. This checks indexing, masks, barriers and the running softmax. It says nothing about speed.
// KERNEL_FILE is the kernel text. usage: PROGRAM, prints one line per shape and fails when an error is above 1e-3.
#include <algorithm>
#include <array>
#include <barrier>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <random>
#include <thread>
#include <vector>
typedef __fp16 half;
typedef float float4 __attribute__((ext_vector_type(4)));
typedef half half4 __attribute__((ext_vector_type(4)));
typedef unsigned uint3 __attribute__((ext_vector_type(3)));
typedef unsigned long ulong_t;
#define ulong ulong_t
#define half4(x) __builtin_convertvector(x, half4)
#define constant const
#define device
#define threadgroup
#define kernel static
#define FOR_UNROLL(x) for (x)
#define host_name(x)
using std::array, std::max, std::exp;
struct ggml_metal_kargs_flash_attn_ext { int32_t ne01, ne02; uint64_t nb01, nb02; int32_t ne11, ne_12_2, ns10; uint64_t nb11, nb12; int32_t ns20; uint64_t nb21, nb22; int32_t ne31; uint64_t nb31; int32_t ne1; float scale; };

struct Simd { std::barrier<> wait{32}; float v[32]; };
static std::unique_ptr<std::barrier<>> all;
static thread_local Simd * simd;
static thread_local int me, my_lane;
enum class mem_flags { mem_threadgroup };
static void threadgroup_barrier(mem_flags) { all->arrive_and_wait(); }
template<class F> static float over(float x, F f) {
    simd->v[my_lane] = x; simd->wait.arrive_and_wait();
    float r = simd->v[0]; for (int i = 1; i < 32; ++i) r = f(r, simd->v[i]);
    simd->wait.arrive_and_wait();
    return r;
}
static float simd_max(float x) { return over(x, [](float a, float b) { return std::max(a, b); }); }
static float simd_sum(float x) { return over(x, [](float a, float b) { return a + b; }); }

template<class T, int N> struct dextents { std::array<int, 2> n; dextents(int a, int b) : n{a, b} {} };
template<class T> struct tensor { T * p; std::array<int, 2> n, s;
    tensor(T * p, dextents<int, 2> e) : p(p), n(e.n), s{1, e.n[0]} {}
    tensor(T * p, dextents<int, 2> e, std::array<int, 2> s) : p(p), n(e.n), s(s) {}
    T & at(int x, int y) const { if (x < 0 || y < 0 || x >= n[0] || y >= n[1]) { puts("outside a tensor"); abort(); } return p[long(x)*s[0] + long(y)*s[1]]; } };
// Each of the 256 threads holds some elements of the result, column first.
template<int R, int W> struct Mine { float v[R*W/256];
    int get_capacity() const { return R*W/256; }
    bool is_valid_element(int) const { return true; }
    std::array<int, 2> get_multidimensional_index(int i) const { const int j = me + i*256; return {j%W, j/W}; }
    float & operator[](int i) { return v[i]; } };
namespace mpp::tensor_ops {
    struct matmul2d_descriptor { enum class mode { multiply, multiply_accumulate }; int r, w, k; bool left, right, relaxed; mode m;
        constexpr matmul2d_descriptor(int r, int w, int k, bool left, bool right, bool relaxed, mode m) : r(r), w(w), k(k), left(left), right(right), relaxed(relaxed), m(m) {} };
    template<matmul2d_descriptor M, int G> struct matmul2d {
        static constexpr int R = M.r, W = M.w, K = M.k; static constexpr bool TR = M.right, ADD = M.m == matmul2d_descriptor::mode::multiply_accumulate;
        template<class A, class B> static float one(const A & a, const B & b, int r, int w) { double s = 0; for (int k = 0; k < K; ++k) s += double(a.at(k, r))*(TR ? b.at(k, w) : b.at(w, k)); return s; }
        template<class A, class B, class O> Mine<R, W> get_destination_cooperative_tensor() { return {}; }
        template<class A, class B, class O> void run(A & a, B & b, tensor<O> & o) { for (int i = me; i < R*W; i += 256) o.at(i%W, i/W) = one(a, b, i/W, i%W); }
        template<class A, class B> void run(A & a, B & b, Mine<R, W> & o) { for (int i = 0; i < o.get_capacity(); ++i) { auto at = o.get_multidimensional_index(i); o[i] = (ADD ? o[i] : 0) + one(a, b, at[1], at[0]); } } };
}
template<int G> constexpr int execution_simdgroups = G;
#include KERNEL_FILE

static bool test(int N, int T, int H, int window, float size) {
    constexpr int D = 128, KV = 2;
    std::mt19937 rng(N + T);
    std::normal_distribution<float> normal;
    std::vector<float> q(size_t(N)*H*D), out(q.size(), NAN);
    std::vector<half> k(size_t(T)*KV*D), v(k.size()), mask(size_t(N)*T);
    for (auto & x : q) x = size*normal(rng);
    for (auto & x : k) x = size*normal(rng);
    for (auto & x : v) x = normal(rng);
    auto seen = [&](int n, int t) { const int at = T - N + n; return t <= at && (!window || t > at - window); };
    const int rows = (N + 31)/32;
    std::vector<char> blocks(rows*T/64);
    for (int n = 0; n < N; ++n) for (int t = 0; t < T; ++t) mask[size_t(n)*T + t] = seen(n, t) ? 0 : -INFINITY;
    for (int r = 0; r < rows; ++r) for (int b = 0; b < T/64; ++b) {
        int open = 0;
        for (int n = 32*r; n < std::min(N, 32*r + 32); ++n) for (int t = 64*b; t < 64*b + 64; ++t) open += seen(n, t);
        blocks[r*T/64 + b] = open == 0 ? 0 : open == 2048 ? 2 : 1;
    }
    ggml_metal_kargs_flash_attn_ext a = {N, H, uint64_t(H)*D*4, D*4, T, KV, KV*D, KV*D*2, D*2, KV*D, KV*D*2, D*2, N, uint64_t(T)*2, H, 1/std::sqrt(float(D))};
    std::vector<char> memory(28944);
    std::vector<std::unique_ptr<Simd>> groups(8);
    for (auto & g : groups) g = std::make_unique<Simd>();
    all = std::make_unique<std::barrier<>>(256);
    std::vector<std::thread> team;
    for (int t = 0; t < 256; ++t) team.emplace_back([&, t] {
        me = t; my_lane = t%32; simd = groups[t/32].get();
        for (unsigned y = 0; y < unsigned(H/2); ++y) for (unsigned x = 0; x < unsigned(rows); ++x) {
            kernel_mp_shared_attention<2>(a, (char *) q.data(), (char *) k.data(), (char *) v.data(), (char *) mask.data(), blocks.data(), out.data(), memory.data(), uint3{x, y, 0}, t%32, t/32);
            all->arrive_and_wait();
        }
    });
    for (auto & t : team) t.join();
    double error = 0, total = 0;
    for (int n = 0; n < N; ++n) for (int h = 0; h < H; ++h) {
        double top = -1e30, sum = 0, r[D] = {};
        std::vector<double> s(T);
        for (int t = 0; t < T; ++t) if (seen(n, t)) { double y = 0; for (int i = 0; i < D; ++i) y += double(q[(size_t(n)*H + h)*D + i])*k[(size_t(t)*KV + h/(H/KV))*D + i]; top = std::max(top, s[t] = y*a.scale); }
        for (int t = 0; t < T; ++t) if (seen(n, t)) { const double p = std::exp(s[t] - top); sum += p; for (int i = 0; i < D; ++i) r[i] += p*v[(size_t(t)*KV + h/(H/KV))*D + i]; }
        for (int i = 0; i < D; ++i) { const double e = out[(size_t(n)*H + h)*D + i] - r[i]/sum; error += e*e; total += r[i]*r[i]/sum/sum; }
    }
    error = std::sqrt(error/total);
    printf("queries %d keys %d heads %d window %d: rms error %.2e of the rms output\n", N, T, H, window, error);
    return error < 1e-3;
}
int main() {
    bool good = test(64, 256, 4, 0, 1);
    good &= test(40, 256, 8, 0, 3);         // a cut block of queries, steep scores that move the reference often
    good &= test(33, 512, 4, 100, 1.5f);    // blocks that are fully masked
    return good ? 0 : 1;
}
