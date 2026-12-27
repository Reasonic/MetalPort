"""Compare full ordered fusion hit masks against exhaustive sequence matching."""
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from validation.gguf import build_fusion_bits as trial


class FusionBitsTest(unittest.TestCase):
    def test_exhaustive(self):
        code = """
#include <stdint.h>
#include <cassert>
#include <vector>
#include <cstddef>
#define GGML_ASSERT assert
constexpr int GGML_METAL_FUSION_MAX=6, GGML_OP_COUNT=4;
struct ggml_tensor { int op; };
struct ggml_cgraph { ggml_tensor **nodes; };
struct rule { std::vector<int> ops; };
std::vector<rule> ggml_metal_fusions;
""" + trial.INDEX + """
int main() {
    for (int i=0;i<64;++i) {
        rule r;
        for (int j=0;j<i%7;++j) r.ops.push_back((i+j)%4);
        ggml_metal_fusions.push_back(r);
    }
    ggml_metal_fusions[63].ops={1,2};
    mp_fusion_index table;
    ggml_tensor t[12]={};
    ggml_tensor * ptr[12];
    const ggml_tensor * nodes[6];
    int ids[6]={1,3,5,7,9,11};
    for(int i=0;i<12;++i) ptr[i]=&t[i];
    ggml_cgraph graph{ptr};
    for(int seq=0;seq<4096;++seq) {
        for(int j=0;j<6;++j) t[ids[j]].op=(seq>>(2*j))&3;
        for(int n=0;n<=6;++n) {
            uint64_t want=0;
            for(int i=0;i<64;++i) {
                auto & v=ggml_metal_fusions[i].ops;
                if(v.size()<2 || int(v.size())>n) continue;
                bool ok=true;
                for(size_t j=0;j<v.size();++j) ok &= v[j]==t[ids[j]].op;
                if(ok) want |= uint64_t(1)<<i;
            }
            assert(table.match(&graph,ids,n,nodes)==want);
        }
    }
}
"""
        with tempfile.TemporaryDirectory() as d:
            exe = str(Path(d) / "test")
            subprocess.run(["clang++", "-std=c++17", "-x", "c++", "-", "-o", exe],
                           input=code, text=True, check=True)
            subprocess.run([exe], check=True)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned(self):
        raw = {}
        for name, expected in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        base = trial.patch_sources(raw, "control")
        src = trial.patch_sources(raw, "fusionBits")
        self.assertEqual({k for k in src if src[k] != base[k]}, {trial.TABLE})
        marker = "        if (!fusion.unsafe)"
        self.assertEqual(src[trial.TABLE].split(marker)[1:], base[trial.TABLE].split(marker)[1:])
        self.assertIn(trial.MATCH, src[trial.TABLE])
