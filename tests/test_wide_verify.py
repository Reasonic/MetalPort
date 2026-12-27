"""Run the wide verification kernels, selector and matcher on the CPU.

A small C++ shim executes the patched shader text with one thread per lane. It
checks addressing, padding, routing and per-column operation order. It cannot
show what the Metal compiler does with the same arithmetic.
"""

from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from validation.gguf import build_wide_verify as wide
from validation.gguf.build_fusion_v5 import HEADER

PINNED = os.getenv("MP_TEST_METAL_SRC") and os.getenv("MP_TEST_GGML_BASE")


def sources():
    root = Path(os.environ["MP_TEST_METAL_SRC"]).resolve()
    raw = {}
    for path, expected in wide.HASHES.items():
        data = (root / path).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise AssertionError(path)
        raw[path] = data.decode()
    return raw


def block(text, marker, start):
    """A top-level definition that contains marker and begins with start."""
    at = text.index(marker)
    begin = text.rindex(start, 0, at + len(marker))
    return text[begin:text.index("\n}", at) + 2] + "\n"


def compile_run(code, *flags, files=()):
    src = Path(os.environ["MP_TEST_METAL_SRC"]).resolve()
    lib = Path(os.environ["MP_TEST_GGML_BASE"]).resolve()
    with tempfile.TemporaryDirectory() as td:
        for name, text in files:
            (Path(td) / name).write_text(text)
        exe = str(Path(td) / "check")
        done = subprocess.run(
            ["clang++", "-std=c++20", "-w", *flags, "-I" + td, "-I" + str(src), "-I" + str(src.parent),
             "-I" + str(src.parent.parent / "include"), "-Wl,-rpath," + str(lib.parent), str(lib),
             "-x", "c++", "-", "-o", exe], input=code.encode(), capture_output=True)
        if done.returncode:
            raise AssertionError(done.stderr.decode()[-6000:])
        done = subprocess.run([exe], capture_output=True, timeout=600)
        if done.returncode:
            raise AssertionError((done.stdout + done.stderr).decode()[-6000:])
        return done.stdout.decode()


@unittest.skipUnless(PINNED, "requires pinned b13044 source and CPU ggml-base")
class WideVerifyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = sources()
        cls.control, cls.trial, cls.audit = [wide.patch_sources(cls.raw, m) for m in wide.MODES]

    def test_scope(self):
        self.assertEqual(self.control, wide.build_replay_fold.patch_sources(self.raw, "replayFold"))
        self.assertEqual({k for k in self.trial if self.trial[k] != self.control[k]},
                         {wide.MV, wide.DEVICE, wide.TABLE, wide.HOST})
        self.assertEqual([k for k in self.trial if self.trial[k] != self.audit[k]], [wide.HOST])
        self.assertNotIn("MPTRACE WIDEVERIFY", self.trial[wide.HOST])
        self.assertEqual(self.audit[wide.HOST].count("MPTRACE WIDEVERIFY"), 5)
        # Every old kernel is untouched, including the four-token ones.
        self.assertTrue(self.trial[wide.MV].startswith(self.control[wide.MV]))
        with self.assertRaises(ValueError):
            wide.patch_sources(self.raw, "unknown")

    def test_arithmetic_text(self):
        """The product and accumulation statements come from the parent verbatim."""
        old = self.control[wide.MV]
        new = self.trial[wide.MV][len(old):]
        for name in ("q6_K_f32_tokens", "q6_K_f32_tokens_halves"):
            a = block(old, f"void kernel_mul_mv_{name}_impl(", "template<")
            b = block(new, f"void kernel_mul_mv_{name}_wide_impl(", "template<")
            part = a[a.index("            FOR_UNROLL (short l = 0; l < 4; ++l) {\n                sums"):]
            part = part[:part.index("sumf[row]")]
            self.assertIn(part, b)
            self.assertIn("dh[0] * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6])", b)
        a = block(old, "void kernel_mul_mv_q8_0_f32_columns_sync_impl(", "template<")
        b = block(new, "void kernel_mul_mv_q8_0_f32_columns_wide_impl(", "template<")
        part = a[a.index("            for (short i = 0; i < NQ; ++i) {"):a.index("        yb +=")]
        self.assertIn(part, b)

    def test_kernels(self):
        """Compare all widths bit for bit with the single-column kernels."""
        text = self.trial[wide.MV]
        parts = [block(text, "helper_mv_reduce_and_write(", "template<")]
        for name in ("q8_0_f32_impl", "q8_0_f32_columns_wide_impl", "q5_K_f32_impl", "q6_K_f32_impl",
                     "q6_K_f32_tokens_wide_impl", "q6_K_f32_tokens_halves_wide_impl",
                     "iq4_xs_f32_impl", "q4_K_f32_impl"):
            parts.append(block(text, f"void kernel_mul_mv_{name}(", "template<"))
        for name in ("q6_K_f32_tokens_wide1", "q6_K_f32_tokens_wide2", "q6_K_f32_tokens_halves_wide1",
                     "q6_K_f32_tokens_halves_wide2", *(f"q8_0_f32_columns_wide{c}" for c in wide.Q8_COLUMNS)):
            parts.append(block(text, f"kernel void kernel_mul_mv_{name}(", "kernel void"))
        parts.append(block(text, "inline float2 mp_short_product(", "template<"))
        parts += [block(text, "uint2 mp_wide_match(", "inline"), block(text, "uint2 mp_wide_peer(", "inline")]
        for name in ("kernel_mp_joint_glu_wide(", "kernel_mp_short_swiglu_wide("):
            parts.append(block(text, "kernel void " + name, "kernel void"))
        parts.append(block(text, "void mp_joint_dot(", "template<"))
        parts.append(block(text, "kernel void kernel_mp_joint_down(", "kernel void"))
        shader = re.sub(r"\[\[.*?\]\]", "", "\n".join(parts))
        out = compile_run(SHIM + shader + UNSHIM + CASES, "-O2", "-ffp-contract=off",
                          files=(("metal_stdlib", STDLIB),))
        self.assertIn("all widths match", out)

    def test_selector(self):
        text = self.trial[wide.DEVICE]
        body = block(text, "ggml_metal_library_get_pipeline_mul_mv(ggml_metal_library_t lib, const ggml_tensor * op, int verify_width) {",
                     "ggml_metal_pipeline_with_params")
        old = block(self.control[wide.DEVICE], "ggml_metal_library_get_pipeline_mul_mv(ggml_metal_library_t lib, const ggml_tensor * op, int verify_width) {",
                    "ggml_metal_pipeline_with_params")
        rename = lambda s, n: s.replace("ggml_metal_library_get_pipeline_mul_mv(", n + "(")
        names = set(re.findall(r'host_name\("(kernel_mul_mv_(?:q5_K|q6_K|q8_0)_f32[^"]*)"', self.trial[wide.MV]))
        known = "static const std::set<std::string> known = {" + ",".join(f'"{n}"' for n in sorted(names)) + "};\n"
        compile_run(SELECT_HEAD + known + rename(old, "before") + rename(body, "after") + SELECT_MAIN)

    def test_matcher(self):
        compile_run(self.trial[wide.TABLE] + MATCH, files=((HEADER, self.trial[HEADER]),))


STDLIB = "#pragma once\ntypedef _Float16 half;\nstruct half2 { half x, y; };\n"

SHIM = r"""
#include <algorithm>
#include <barrier>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <thread>
#include <vector>
#include "metal_stdlib"
#define GGML_COMMON_DECL_METAL
#include "ggml-common.h"
#include "ggml-metal-impl.h"
typedef unsigned long ulong;
using host_thread = std::thread;
template<class T, int N> struct Base;
template<class T> struct Base<T,2> { T x=0, y=0; };
template<class T> struct Base<T,3> { T x=0, y=0, z=0; };
template<class T> struct Base<T,4> { T x=0, y=0, z=0, w=0; };
template<class T, int N> struct Vec : Base<T,N> {
    Vec() {}
    Vec(T a) { for (int i=0;i<N;++i) (*this)[i]=a; }
    template<class A, class B> Vec(A a, B b) requires (N==2) { (*this)[0]=T(a); (*this)[1]=T(b); }
    template<class A, class B, class C> Vec(A a, B b, C c) requires (N==3) { (*this)[0]=T(a); (*this)[1]=T(b); (*this)[2]=T(c); }
    template<class A, class B, class C, class D> Vec(A a, B b, C c, D d) requires (N==4) { (*this)[0]=T(a); (*this)[1]=T(b); (*this)[2]=T(c); (*this)[3]=T(d); }
    Vec(Vec<T,2> a, Vec<T,2> b) requires (N==4) { (*this)[0]=a[0]; (*this)[1]=a[1]; (*this)[2]=b[0]; (*this)[3]=b[1]; }
    T & operator[](int i) { return ((T *)this)[i]; }
    T operator[](int i) const { return ((const T *)this)[i]; }
    Vec operator+(Vec b) const { Vec r; for (int i=0;i<N;++i) r[i]=(*this)[i]+b[i]; return r; }
    Vec operator*(Vec b) const { Vec r; for (int i=0;i<N;++i) r[i]=(*this)[i]*b[i]; return r; }
    template<class S> requires std::is_arithmetic_v<S> Vec operator+(S b) const { return *this + Vec(T(b)); }
    template<class S> requires std::is_arithmetic_v<S> Vec operator*(S b) const { return *this * Vec(T(b)); }
    Vec & operator+=(Vec b) { return *this = *this + b; }
};
template<class T, int N> Vec<T,N> operator*(half a, Vec<T,N> b) { return Vec<T,N>(T(a))*b; }
template<class T, int N> Vec<T,N> min(Vec<T,N> a, Vec<T,N> b) { for (int i=0;i<N;++i) a[i]=std::min(a[i],b[i]); return a; }
using float2=Vec<float,2>; using float4=Vec<float,4>;
using uint2=Vec<uint,2>; using uint3=Vec<uint,3>; using uint4=Vec<uint,4>; using int4=Vec<int,4>;

struct Lane { int lane, sg; std::barrier<> * simd, * team; char (* slots)[32][16]; };
thread_local Lane self;
template<class T> void share(T x, T * all) {
    static_assert(sizeof(T) <= 16);
    memcpy(self.slots[self.sg][self.lane], &x, sizeof(x));
    self.simd->arrive_and_wait();
    for (int i=0;i<32;++i) memcpy(&all[i], self.slots[self.sg][i], sizeof(x));
    self.simd->arrive_and_wait();
}
template<class T> T simd_sum(T x) { T all[32]; share(x,all); T r=all[0]; for (int i=1;i<32;++i) r=r+all[i]; return r; }
template<class T> T simd_shuffle(T x, ushort i) { T all[32]; share(x,all); return all[i]; }
template<class T> T simd_shuffle_xor(T x, ushort i) { return simd_shuffle(x, ushort(self.lane^i)); }
enum class mem_flags { mem_threadgroup };
void threadgroup_barrier(mem_flags) { self.team->arrive_and_wait(); }
uint popcount(uint x) { return std::popcount(x); }
uint clz(uint x) { return std::countl_zero(x); }
uint ctz(uint x) { return std::countr_zero(x); }

short FC_mul_mv_nsg=2, FC_mul_mv_ne12=1, FC_mul_mv_r2=1, FC_mul_mv_r3=1;
#define N_SIMDWIDTH 32
#define FOR_UNROLL(x) for (x)
#define device
#define constant
#define threadgroup
#define thread
#define kernel static
static const float kvalues_iq4nl_f[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
"""

UNSHIM = "\n#undef device\n#undef constant\n#undef threadgroup\n#undef thread\n#undef kernel\n"

CASES = r"""
// Persistent lanes visit every group in turn, as one simulated threadgroup.
void run(int nsg, std::vector<uint3> groups, std::function<void(uint3,ushort,ushort)> body) {
    std::barrier<> team(nsg*32);
    std::vector<std::unique_ptr<std::barrier<>>> simd;
    for (int i=0;i<nsg;++i) simd.push_back(std::make_unique<std::barrier<>>(32));
    static char slots[4][32][16];
    std::vector<host_thread> all;
    for (int i=0;i<nsg*32;++i) all.emplace_back([&,i] {
        self = {i%32, i/32, simd[i/32].get(), &team, slots};
        for (auto g : groups) { body(g, ushort(i%32), ushort(i/32)); team.arrive_and_wait(); }
    });
    for (auto & t : all) t.join();
}
std::vector<uint3> grid(int x, int y, int z=1) {
    std::vector<uint3> r;
    for (int k=0;k<z;++k) for (int j=0;j<y;++j) for (int i=0;i<x;++i) r.push_back(uint3(i,j,k));
    return r;
}
std::mt19937 rng(7);
template<class B> std::vector<B> blocks(size_t n) {
    std::vector<B> v(n);
    for (size_t i=0;i<n*sizeof(B);++i) ((uint8_t *)v.data())[i]=rng();
    for (auto & b : v) {
        b.d = half(float(int(rng()%2001)-1000)/4096.f);
        if constexpr (requires { b.dmin; }) b.dmin = half(float(rng()%1000)/4096.f);
    }
    return v;
}
std::vector<float> noise(size_t n) {
    std::normal_distribution<float> d;
    std::vector<float> v(n);
    for (auto & x : v) x=d(rng);
    return v;
}
void same(const std::vector<float> & a, const std::vector<float> & b, const char * what, int width, int k) {
    for (size_t i=0;i<a.size();++i) if (memcmp(&a[i],&b[i],4)) {
        printf("%s width %d K %d differs at %zu: %a %a\n",what,width,k,i,a[i],b[i]); exit(1);
    }
}
template<class B> ggml_metal_kargs_mul_mv dense(int k, int rows, int width, int pitch, int per) {
    ggml_metal_kargs_mul_mv a = {};
    a.ne00=a.ne10=k; a.ne01=a.ne0=rows; a.ne02=a.ne12=1; a.ne11=a.ne1=width;
    a.nb00=sizeof(B); a.nb01=k/per*sizeof(B); a.nb02=a.nb03=a.nb01*rows;
    a.nb10=4; a.nb11=pitch*4; a.nb12=a.nb13=a.nb11*width;
    return a;
}
typedef void (*Plain)(ggml_metal_kargs_mul_mv &, const char *, const char *, char *, uint3, ushort, ushort);
typedef void (*Shared)(ggml_metal_kargs_mul_mv &, const char *, const char *, char *, char *, uint3, ushort, ushort);
static char pool[65536];

void q6() {
    const int rows=16;
    for (int k : {256, 512, 1280}) {
        const int pitch=k+12;
        auto w=blocks<block_q6_K>(k/256*rows);
        auto x=noise(pitch*8);
        for (int n=2;n<=8;++n) {
            auto a=dense<block_q6_K>(k,rows,n,pitch,256);
            std::vector<float> ref(rows*8+7,-77.f), got=ref;
            FC_mul_mv_nsg=2;
            run(2,grid(rows/4,n),[&](uint3 g,ushort l,ushort s) {
                kernel_mul_mv_q6_K_f32_impl<2,ggml_metal_kargs_mul_mv &>(a,(char *)w.data(),(char *)x.data(),(char *)ref.data(),nullptr,g,l,s); });
            Plain f = n>4 ? kernel_mul_mv_q6_K_f32_tokens_wide2 : kernel_mul_mv_q6_K_f32_tokens_wide1;
            run(2,grid(rows/4,1),[&](uint3 g,ushort l,ushort s) { f(a,(char *)w.data(),(char *)x.data(),(char *)got.data(),g,l,s); });
            same(ref,got,"q6",n,k);
            if (k!=256) continue;
            std::fill(got.begin(),got.end(),-77.f);
            f = n>4 ? kernel_mul_mv_q6_K_f32_tokens_halves_wide2 : kernel_mul_mv_q6_K_f32_tokens_halves_wide1;
            run(2,grid(rows/4,1),[&](uint3 g,ushort l,ushort s) { f(a,(char *)w.data(),(char *)x.data(),(char *)got.data(),g,l,s); });
            same(ref,got,"q6 halves",n,k);
        }
    }
}
void q5() {
    const int rows=16, k=1280, n=5, pitch=k+4;
    auto w=blocks<block_q5_K>(k/256*rows);
    auto x=noise(pitch*n);
    auto a=dense<block_q5_K>(k,rows,n,pitch,256);
    std::vector<float> ref(rows*n), got=ref;
    FC_mul_mv_nsg=2;
    run(2,grid(rows/2,n),[&](uint3 g,ushort l,ushort s) {
        kernel_mul_mv_q5_K_f32_impl<1,ggml_metal_kargs_mul_mv &>(a,(char *)w.data(),(char *)x.data(),(char *)ref.data(),nullptr,g,l,s); });
    run(2,grid(rows/8,n),[&](uint3 g,ushort l,ushort s) {
        kernel_mul_mv_q5_K_f32_impl<4,ggml_metal_kargs_mul_mv &>(a,(char *)w.data(),(char *)x.data(),(char *)got.data(),nullptr,g,l,s); });
    same(ref,got,"q5 team",n,k);
}
void q8() {
    const int rows=6;
    Shared f[] = {kernel_mul_mv_q8_0_f32_columns_wide3, nullptr, kernel_mul_mv_q8_0_f32_columns_wide5,
        kernel_mul_mv_q8_0_f32_columns_wide6, kernel_mul_mv_q8_0_f32_columns_wide7, kernel_mul_mv_q8_0_f32_columns_wide8};
    for (int k : {256, 1056}) {
        const int pitch=k+4;
        auto w=blocks<block_q8_0>(k/32*rows);
        auto x=noise(pitch*8);
        for (int n : {3,5,6,7,8}) {
            auto a=dense<block_q8_0>(k,rows,n,pitch,32);
            std::vector<float> ref(rows*8+7,-77.f), got=ref;
            FC_mul_mv_nsg=4;
            run(4,grid(rows/2,n),[&](uint3 g,ushort l,ushort s) {
                kernel_mul_mv_q8_0_f32_impl<2,ggml_metal_kargs_mul_mv &>(a,(char *)w.data(),(char *)x.data(),(char *)ref.data(),pool,g,l,s); });
            memset(pool,0x7f,sizeof(pool));
            run(4,grid(rows/2,1),[&](uint3 g,ushort l,ushort s) { f[n-3](a,(char *)w.data(),(char *)x.data(),(char *)got.data(),pool,g,l,s); });
            for (size_t i=n*8*rows*4;i<4096;++i) assert(pool[i]==0x7f);
            same(ref,got,"q8",n,k);
        }
    }
}
void pairs() {
    // Every slot of every 64-slot layout is claimed exactly once per row half.
    for (int trial=0;trial<20000;++trial) {
        const int total=8*(2+trial%7), kinds=1+rng()%64;
        int id[64]; bool hit[64][2]={};
        for (int i=0;i<total;++i) id[i]=int(rng()%kinds);
        for (int s=0;s<total;++s) {
            uint2 m(0u,0u);
            for (int i=0;i<total;++i) if (id[i]==id[s]) m[i/32] |= 1u<<(i%32);
            const uint2 p=mp_wide_peer(m,s);
            assert(p.x<uint(total) && id[p.x]==id[s]);
            for (int sg=0;sg<2;++sg) {
                const int dest=sg ? p.x : s, part=p.y==2 ? sg : p.y;
                assert(!hit[dest][part]); hit[dest][part]=true;
            }
        }
        for (int i=0;i<total;++i) assert(hit[i][0] && hit[i][1]);
    }
}
void experts() {
    const int k=512, inner=512, out=32, count=12;
    auto gate=blocks<block_iq4_xs>(size_t(k/256)*inner*count), up=blocks<block_iq4_xs>(size_t(k/256)*inner*count);
    auto down=blocks<block_q4_K>(size_t(inner/256)*out*count);
    for (int n=2;n<=8;++n) {
        const int stride=11, slots=8*n;
        std::vector<int> ids(stride*n,1<<20);
        for (int i=0;i<slots;++i) ids[i/8*stride+i%8] = rng()%13 ? int(rng()%count) : -1;
        auto x=noise(k*n);
        ggml_metal_kargs_mul_mv_id a={};
        a.nei0=8; a.nei1=n; a.nbi1=stride*4; a.ne00=a.ne10=k; a.ne01=inner; a.ne02=count;
        a.nb00=sizeof(block_iq4_xs); a.nb01=k/256*a.nb00; a.nb02=a.nb01*inner;
        a.ne11=1; a.ne12=n; a.ne13=1; a.nb10=4; a.nb11=a.nb12=k*4; a.ne0=inner; a.ne1=8; a.nb1=inner*4; a.nr0=2;
        FC_mul_mv_nsg=2;
        // The parent runs one plain product per slot, then a separate SwiGLU.
        std::vector<uint3> tiles, singles;
        for (int s=0;s<slots;++s) for (int t : {0,127}) { tiles.push_back(uint3(t,0,s)); singles.push_back(uint3(t,0,s)); }
        std::vector<float> g(inner*slots,-77.f), u=g, ref=g, got=g, alone=g;
        auto one=dense<block_iq4_xs>(k,inner,1,k,256);
        run(2,singles,[&](uint3 p,ushort l,ushort s) {
            const int slot=p.z, e=ids[slot/8*stride+slot%8];
            p.z=0;
            if (e<0) return;
            for (auto [w,y] : {std::pair{&gate,&g},std::pair{&up,&u}})
                kernel_mul_mv_iq4_xs_f32_impl<2>(one,(char *)w->data()+e*a.nb02,(char *)(x.data()+slot/8*k),(char *)(y->data()+slot*inner),pool,p,l,s);
        });
        for (int s=0;s<slots;++s) for (int t : {0,127}) for (int r=0;r<4;++r) {
            const int i=s*inner+t*4+r;
            if (ids[s/8*stride+s%8]>=0) ref[i]=(g[i]/(1.0f+exp(-g[i])))*u[i];
        }
        std::vector<int4> plan(slots+1); plan[slots].x=1234;
        run(2,tiles,[&](uint3 p,ushort l,ushort s) {
            kernel_mp_joint_glu_wide(a,plan.data(),(char *)gate.data(),(char *)x.data(),got.data(),(char *)ids.data(),(char *)up.data(),(float *)pool,p,l,s); });
        same(ref,got,"joint glu",n,k);
        assert(plan[slots].x==1234);
        run(2,tiles,[&](uint3 p,ushort l,ushort s) {
            kernel_mp_short_swiglu_wide(a,(char *)gate.data(),(char *)x.data(),alone.data(),(char *)ids.data(),(char *)up.data(),(float *)pool,p,l,s); });
        for (int s=0;s<slots;++s) if (ids[s/8*stride+s%8]<0) for (int t : {0,127}) for (int r=0;r<4;++r) ref[s*inner+t*4+r]=0;
        same(ref,alone,"short glu",n,k);
        // The down projection reads the plan written above.
        auto hidden=noise(inner*slots);
        std::vector<float> y0(out*slots,0.f), y1(out*slots+3,-77.f);
        auto low=dense<block_q4_K>(inner,out,1,inner,256);
        run(2,grid(out/4,1,slots),[&](uint3 p,ushort l,ushort s) {
            const int slot=p.z, e=ids[slot/8*stride+slot%8];
            p.z=0;
            if (e>=0) kernel_mul_mv_q4_K_f32_impl<2>(low,(char *)down.data()+e*low.nb02,(char *)(hidden.data()+slot*inner),(char *)(y0.data()+slot*out),nullptr,p,l,s); });
        auto b=a; b.ne0=out; b.nb01=low.nb01; b.nb02=low.nb02;
        run(2,grid(out/16,1,slots),[&](uint3 p,ushort l,ushort s) {
            kernel_mp_joint_down(b,plan.data(),(char *)down.data(),hidden.data(),y1.data(),p,l,s); });
        for (int i=0;i<3;++i) assert(y1[out*slots+i]==-77.f);
        same(y0,y1,"joint down",n,k);
    }
}
int main() { pairs(); q6(); q5(); q8(); experts(); puts("all widths match"); }
"""

SELECT_HEAD = r"""
#include "ggml-impl.h"
#include "ggml-metal-device.h"
#include "ggml-metal-impl.h"
#include <cassert>
#include <set>
#include <string>
static std::string chosen;
static int dummy;
extern "C" {
ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline(ggml_metal_library_t, const char * name) {
    chosen=name; ggml_metal_pipeline_with_params p={}; p.pipeline=(ggml_metal_pipeline_t)&dummy; return p;
}
ggml_metal_pipeline_with_params ggml_metal_library_compile_pipeline(ggml_metal_library_t, const char *, const char *, ggml_metal_cv_t) { abort(); }
ggml_metal_cv_t ggml_metal_cv_init(void) { abort(); }
void ggml_metal_cv_free(ggml_metal_cv_t) { abort(); }
void ggml_metal_cv_set_int16(ggml_metal_cv_t, int16_t, int32_t) { abort(); }
void ggml_metal_cv_set_bool(ggml_metal_cv_t, bool, int32_t) { abort(); }
}
"""

SELECT_MAIN = r"""
int main() {
    auto * c=ggml_init({1<<22,nullptr,true});
    auto shape=[&](ggml_type t,int k,int rows,int n) {
        return ggml_mul_mat(c,ggml_new_tensor_2d(c,t,k,rows),ggml_new_tensor_2d(c,GGML_TYPE_F32,k,n));
    };
    auto pick=[&](auto f,ggml_tensor * op,int width) {
        auto p=f(nullptr,op,width);
        chosen=chosen.substr(0,chosen.find("_nsg="));
        assert(known.count(chosen));
        return p;
    };
    struct Case { ggml_type type; int k, rows; const char * base; };
    const Case cases[]={{GGML_TYPE_Q5_K,2048,12288,"q5"},{GGML_TYPE_Q6_K,256,8192,"half"},{GGML_TYPE_Q6_K,2048,248320,"q6"},
        {GGML_TYPE_Q8_0,4096,2048,"q8"},{GGML_TYPE_Q8_0,8192,260,"q8"},{GGML_TYPE_Q8_0,2048,64,"q8"}};
    for (auto & t : cases) for (int n=1;n<=9;++n) {
        auto * op=shape(t.type,t.k,t.rows,n);
        if (t.rows==248320) { ggml_set_name(op,"result_output"); ggml_set_output(op); }
        // Outside a verification graph, and at width one, four or nine, nothing changes.
        for (int width : {0,n}) {
            auto a=pick(before,op,width); auto old=chosen;
            auto b=pick(after,op,width);
            if (width && n>=2 && n<=8 && n!=4) continue;
            assert(old==chosen && a.nr0==b.nr0 && a.nr1==b.nr1 && a.nsg==b.nsg && a.smem==b.smem);
        }
        if (n<2 || n>8 || n==4) continue;
        const std::string base=t.base, bank=n>4 ? "wide2" : "wide1";
        auto p=pick(after,op,n);
        if (base=="q5") assert(chosen=="kernel_mul_mv_q5_K_f32_team" && p.nr0==4 && p.nr1==1 && p.nsg==2);
        if (base=="q6") assert(chosen=="kernel_mul_mv_q6_K_f32_tokens_"+bank);
        if (base=="half") assert(chosen=="kernel_mul_mv_q6_K_f32_tokens_halves_"+bank);
        if (base=="q6" || base=="half") assert(p.nr0==2 && p.nsg==2 && p.nr1==(n>4 ? 8 : 4));
        if (base=="q8" && n>2) assert(chosen=="kernel_mul_mv_q8_0_f32_columns_wide"+std::to_string(n) &&
            p.nr0==2 && p.nsg==4 && p.nr1==n && p.smem==size_t(n)*32);
        if (base=="q8" && n==2) assert(chosen=="kernel_mul_mv_q8_0_f32_columns");
    }
    // Odd rows and partial blocks keep the old routes.
    for (auto * op : {shape(GGML_TYPE_Q8_0,512,129,7),shape(GGML_TYPE_Q6_K,512,258,7),shape(GGML_TYPE_Q5_K,512,512,7)}) {
        pick(before,op,7); auto old=chosen; pick(after,op,7); assert(old==chosen);
    }
    ggml_free(c);
}
"""

MATCH = r"""
#include <cassert>
ggml_metal_buffer_id ggml_metal_buffer_get_id(ggml_metal_buffer_t, const ggml_tensor *) { abort(); }
bool ggml_metal_op_mul_mat_use_mma(const ggml_tensor *) { abort(); }
bool ggml_metal_op_mul_mat_may_use_mma(const ggml_tensor *) { abort(); }
int main() {
    // Modes: normal, gate reused by GLU, extra reader, six experts.
    for (int mode=0;mode<4;++mode) for (int n=1;n<=9;++n) {
        auto * c=ggml_init({1<<20,nullptr,true});
        auto * g=ggml_new_graph_custom(c,128,false);
        auto * gw=ggml_new_tensor_3d(c,GGML_TYPE_IQ4_XS,2048,512,256);
        auto * uw=ggml_new_tensor_3d(c,GGML_TYPE_IQ4_XS,2048,512,256);
        auto * dw=ggml_new_tensor_3d(c,GGML_TYPE_Q4_K,512,2048,256);
        auto * x=ggml_new_tensor_3d(c,GGML_TYPE_F32,2048,1,n);
        auto * ids=ggml_new_tensor_2d(c,GGML_TYPE_I32,mode==3 ? 6 : 8,n);
        auto * gate=ggml_mul_mat_id(c,gw,x,ids);
        auto * up=ggml_mul_mat_id(c,uw,x,ids);
        auto * glu=ggml_swiglu_split(c,gate,up);
        auto * down=ggml_mul_mat_id(c,dw,glu,ids);
        ggml_build_forward_expand(g,gate);
        ggml_build_forward_expand(g,up);
        ggml_build_forward_expand(g,down);
        if (mode==2) ggml_build_forward_expand(g,ggml_sqr(c,glu));
        uintptr_t ptr=0x100000000ULL;
        for (auto * t : {gw,uw,dw,x,ids,gate,up,glu,down}) { t->data=(void *)ptr; ptr+=0x40000000ULL; }
        if (mode==1) glu->data=gate->data;
        const ggml_tensor * nodes[]={gate,up,glu,down};
        std::vector<int> idx;
        for (int i=0;i<ggml_graph_n_nodes(g);++i) idx.push_back(i);
        assert(ggml_graph_node(g,0)==gate);
        int count=1;
        const auto * f=ggml_metal_fusion_next(g,idx.data(),idx.size(),0,GGML_METAL_FUSION_FULL,&count);
        const bool wide=n>=2 && n<=8 && mode!=3;
        const bool joint=f && f->id==GGML_METAL_FUSION_MP_JOINT;
        const bool pair=f && f->id==GGML_METAL_FUSION_MP_EXPERT;
        assert(joint==(wide && mode<2));
        assert(pair==(wide && mode==2));
        if (joint) assert(count==4 && mp_plan_buffer(nodes)==(mode==1 ? 1 : 0));
        if (pair) assert(count==3);
        ggml_free(c);
    }
}
"""


if __name__ == "__main__":
    unittest.main()
