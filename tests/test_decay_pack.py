"""Check the prompt gate schedule and real GGML snapshot bounds on CPU."""

from hashlib import sha256
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from validation.gguf import build_decay_pack as pack
from validation.gguf.build_fusion_v5 import TABLE


class DecayPackTest(unittest.TestCase):
    def test_pair_schedule(self):
        for heads, steps in ((1, 1024), (32, 2048), (7, 2043), (3, 8192)):
            gates = [(i, i+0.25) for i in range(heads*steps)]
            for h in range(heads):
                pair = gates[h]
                for t in range(steps):
                    self.assertEqual(pair, gates[heads*t+h])
                    if t+1 < steps:
                        pair = gates[h+(t+1)*heads]
            self.assertLessEqual(len(gates)*8, 128*128*heads*4)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC") and os.getenv("MP_TEST_GGML_BASE"),
                         "requires pinned b13044 source and CPU ggml-base")
    def test_pinned(self):
        src = Path(os.environ["MP_TEST_METAL_SRC"]).resolve()
        lib = Path(os.environ["MP_TEST_GGML_BASE"]).resolve()
        raw = {}
        for path, expected in pack.HASHES.items():
            data = (src / path).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[path] = data.decode()
        control, trial = [pack.patch_sources(raw, m) for m in pack.MODES]
        self.assertEqual(control, pack.build_proof.patch_sources(raw, "control"))
        self.assertEqual({k for k in trial if trial[k] != control[k]}, {pack.HOST, pack.DELTA, pack.ARGS})
        shader = trial[pack.DELTA]
        start = shader.index("            const float4 kt =", shader.index(pack.LOOP))
        end = shader.index("        } else if (args.ne22 >= 1024)", start)
        self.assertIn(shader[start:end], control[pack.DELTA])
        self.assertEqual(shader[start:end].count("simd_sum("), 2)
        self.assertIn("exp(gate[i]), beta[i]", shader)
        self.assertIn("ggml_metal_encoder_memory_barrier(enc);", pack.ENCODE)
        table = trial[TABLE]
        check = table.index("static bool ggml_metal_fusion_check_gdn_cache(")
        code = '#include "ggml-metal-fusion.h"\n#include "ggml-impl.h"\n#include <algorithm>\n'
        code += table[check:table.index("\n}", check)+2] + pack.CHECK + GRAPH
        with tempfile.TemporaryDirectory() as folder:
            exe = str(Path(folder) / "decays")
            subprocess.run(["clang++", "-std=c++17", "-I"+str(src), "-I"+str(src.parent),
                            "-I"+str(src.parent.parent/"include"), "-Wl,-rpath,"+str(lib.parent),
                            str(lib), "-x", "c++", "-", "-o", exe], input=code.encode(), check=True)
            subprocess.run([exe], check=True)


GRAPH = r"""
#include <cassert>
int main() {
    for (int mode=0; mode<14; ++mode) {
        auto * c = ggml_init({1<<20, nullptr, true});
        uintptr_t ptr = 0x100000000ULL;
        auto allocate = [&](ggml_tensor * t) {
            t->data = reinterpret_cast<void *>(ptr);
            ptr += 0x10000000;
            return t;
        };
        auto tensor = [&](int w, int h, int t) {
            return allocate(ggml_new_tensor_3d(c, GGML_TYPE_F32,w,h,t));
        };
        const int n = mode==1 ? 1024 : mode==2 ? 8192 : mode==4 ? 1023 : mode==5 ? 8193 : 2048;
        const int h = mode==3 ? 16 : 32;
        const int width = mode==6 ? 128 : 1;
        auto * gate = tensor(width,h,n);
        auto * beta = tensor(1,h,n);
        auto * state = tensor(128,128,h);
        auto * nr = allocate(ggml_new_tensor_1d(c,GGML_TYPE_I32,1));
        auto * op = allocate(ggml_gated_delta_net_ext(c,tensor(128,h/2,n),tensor(128,h/2,n),
                tensor(128,h,n),gate,beta,state,tensor(128,h/2,4),tensor(128,h,4),tensor(width,h,8),nr,false));
        auto * graph = ggml_new_graph_custom(c, 128, false);
        const size_t bytes = 128*h*n*4;
        auto * tail = ggml_view_2d(c,op,128*128*h,1,128*128*h*4,bytes);
        auto * dst = tensor(128*128*h,1,1);
        auto * copy = ggml_cpy(c,tail,dst);
        ggml_build_forward_expand(graph,copy);
        auto * scores = ggml_view_4d(c,op,128,h,n,1,128*4,128*h*4,bytes,0);
        ggml_build_forward_expand(graph,scores);
        const ggml_tensor * nodes[] = {op,copy};
        assert(ggml_metal_fusion_check_gdn_cache(nullptr,nodes,graph,nullptr,0,GGML_METAL_FUSION_FULL));
        if (mode==7) ggml_set_output(tail);
        if (mode==8) ggml_build_forward_expand(graph,ggml_sqr(c,tail));
        if (mode==9) ggml_build_forward_expand(graph,ggml_sqr(c,op));
        if (mode==10) gate->data = (char *)op->data+bytes;
        if (mode==11) dst->data = (char *)op->data+bytes+4;
        if (mode==12) op->ne[1] = n;
        if (mode==13) scores->view_offs = 4;
        assert(graph->nodes[0] == op);
        assert(mp_decay_pairs(graph,0,copy) == (mode<4 ? n*h : 0));
        ggml_free(c);
    }
}
"""
