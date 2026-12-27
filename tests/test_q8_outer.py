"""Compile the four-token product as CPU vector code and compare all bits."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from validation.gguf import build_q8_outer as trial


class OuterTest(unittest.TestCase):
    def test_pitched(self):
        fragment = trial.OUTER.replace("float4(yb", "(float4){yb").replace("3*pitch]);", "3*pitch]};")
        source = """
#include <cstdint>
#include <cassert>
#include <cstring>
#include <random>
#define FOR_UNROLL for
#define device
using float4 = float __attribute__((ext_vector_type(4)));
using char2 = int8_t __attribute__((ext_vector_type(2)));
struct block { _Float16 d; int8_t qs[32]; };
static_assert(sizeof(block)==34 && alignof(block)>=alignof(char2));
int main(){
    std::mt19937 rng(171);
    constexpr short NR0=2,NQ=8;
    block ax[2][256];
    float input[4*8200];
    for(auto &v:input) v=(int(rng()%2001)-1000)/317.f;
    for(auto &rows:ax) for(auto &t:rows){
        t.d=(int(rng()%401)-200)/193.f;
        for(auto &q:t.qs) q=int(rng()%256)-128;
    }
    for(int pitch:{2048,4096,8200}) for(int il=0;il<4;++il) for(int start=0;start<32;++start){
        float sumf[4][NR0]={},ref[4][NR0]={};
        for(int ib=start;ib<pitch/32;ib+=32){
            const float *yb=input+ib*32+il*NQ;
            for(int c=0;c<4;++c) for(int r=0;r<NR0;++r){
                float v=0;
                for(int j=0;j<NQ;++j) v+=ax[r][ib].qs[il*NQ+j]*yb[j+c*pitch];
                ref[c][r]+=v*ax[r][ib].d;
            }
""" + fragment + """
        }
        assert(!memcmp(sumf,ref,sizeof(ref)));
    }
}
"""
        with tempfile.TemporaryDirectory() as d:
            binary = str(Path(d)/"outer")
            subprocess.run(["clang++", "-std=c++17", "-ffp-contract=off", "-O2", "-x", "c++",
                            "-", "-o", binary], input=source, text=True, check=True)
            subprocess.run([binary], check=True)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_layout(self):
        raw = {}
        for key, digest in trial.HASHES.items():
            buf = (Path(os.environ["MP_TEST_METAL_SRC"])/key).read_bytes()
            self.assertEqual(hashlib.sha256(buf).hexdigest(), digest)
            raw[key] = buf.decode()
        base = trial.patch_sources(raw, "control")
        new = trial.patch_sources(raw, "q8Outer")
        self.assertEqual([k for k in base if base[k] != new[k]], [trial.MV])
        self.assertEqual(new[trial.MV].count(trial.OUTER), 1)
        tag = "    // Each SIMD group publishes"
        self.assertEqual(base[trial.MV].split(tag)[1:], new[trial.MV].split(tag)[1:])
