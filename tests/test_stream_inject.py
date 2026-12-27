"""Pinned graph and CPU address checks for the short residual injector."""

from hashlib import sha256
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from validation.gguf import build_stream_inject as inject


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


class StreamInjectTest(unittest.TestCase):
    def test_strided_coefficients_and_streams(self):
        for width, count, pitch in ((256, 2, 4), (2048, 4, 260), (512, 7, 19)):
            logits = [float("nan")] * (count*pitch)
            gates = []
            for t in range(count):
                for h in range(4):
                    value = f32((4*t+h-8)*0.625)
                    logits[t*pitch+pitch-4+h] = value
                    gates.append(value)
            sigmoid = [f32(1.0/f32(1.0+f32(math.exp(-x)))) for x in gates]
            weights = [f32(2.0*s+0.0) for s in sigmoid]
            src = [f32(i*0.023) for i in range(width*count)]
            residual = [f32(-0.001*i) for i in range(4*width*count)]
            ref = [f32(src[t*width+i]*weights[4*t+h]+residual[(4*t+h)*width+i])
                   for t in range(count) for h in range(4) for i in range(width)]
            actual = [None] * len(ref)
            gate = logits[pitch-4:]
            for t in range(count):
                for group in range(width//256):
                    sig = [f32(1/f32(1+f32(math.exp(-gate[t*pitch+tid])))) for tid in range(4)]
                    for tid in range(128):
                        i = group*128 + tid
                        for h in range(4):
                            j = (t*4+h)*(width//2) + i
                            for k in range(2):
                                x = src[t*width+2*i+k]
                                actual[2*j+k] = f32(x*f32(2*sig[h])+residual[2*j+k])
            self.assertEqual(actual, ref)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC") and os.getenv("MP_TEST_GGML_BASE"),
                         "requires pinned b13044 source and CPU ggml-base")
    def test_real_graph_matcher(self):
        src = Path(os.environ["MP_TEST_METAL_SRC"]).resolve()
        lib = Path(os.environ["MP_TEST_GGML_BASE"]).resolve()
        raw = {}
        for path, expected in inject.HASHES.items():
            data = (src/path).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[path] = data.decode()
        base, trial = [inject.patch_sources(raw, m) for m in inject.MODES]
        self.assertEqual(base, inject.build_proof.patch_sources(raw, "control"))
        self.assertEqual({k for k in trial if base[k] != trial[k]},
                         {inject.HOST, inject.TABLE, inject.HEADER, inject.MISC})
        self.assertIn("ggml_nrows(update) < 32", base[inject.TABLE])
        self.assertIn("xv*post_reg[idst] + rv", base[inject.MISC])
        self.assertIn("GGML_UNARY_OP_SIGMOID", base[inject.HOST])
        self.assertIn("MP_STREAM_INJECT %d %d %u", trial[inject.HOST])
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            (tmp/inject.HEADER).write_text(trial[inject.HEADER])
            exe = str(tmp/"fusion")
            code = trial[inject.TABLE] + GRAPH
            subprocess.run(["clang++", "-std=c++17", "-I"+name, "-I"+str(src),
                            "-I"+str(src.parent), "-I"+str(src.parent.parent/"include"),
                            "-Wl,-rpath,"+str(lib.parent), str(lib), "-x", "c++", "-", "-o", exe],
                           input=code.encode(), check=True)
            subprocess.run([exe], check=True)


GRAPH = r"""
#include <cassert>
// Unreachable dependencies of unrelated patterns. Keep the test CPU-only.
ggml_metal_buffer_id ggml_metal_buffer_get_id(ggml_metal_buffer_t, const ggml_tensor *) { abort(); }
bool ggml_metal_op_mul_mat_use_mma(const ggml_tensor *) { abort(); }
bool ggml_metal_op_mul_mat_may_use_mma(const ggml_tensor *) { abort(); }
int main() {
    for (int i = 0; i < 14; ++i) {
        auto * c = ggml_init({1<<20, nullptr, true});
        auto * g = ggml_new_graph_custom(c,128,false);
        const int n = i == 1 ? 2 : i == 2 ? 7 : i == 3 ? 1 : i == 4 ? 8 : 4;
        const int width = i == 1 ? 512 : i == 5 ? 2047 : 2048;
        auto * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, width, n);
        auto * residual = ggml_new_tensor_3d(c, GGML_TYPE_F32, width, 4, n);
        auto * proj = ggml_new_tensor_2d(c, GGML_TYPE_F32, 260, n);
        auto * gate = ggml_view_2d(c, proj, 4, n, proj->nb[1], 256*sizeof(float));
        auto * sig = i == 6 ? ggml_silu(c,gate) : ggml_sigmoid(c,gate);
        auto * scale = ggml_scale(c,sig,i == 7 ? 1.5f : 2.0f);
        auto * comb = i == 8 ? ggml_new_tensor_3d(c, GGML_TYPE_F32, 4,4,n) : nullptr;
        auto * out = ggml_dsv4_hc_post(c,x,residual,scale,comb);
        ggml_build_forward_expand(g,out);
        if (i == 9) ggml_set_output(scale);
        if (i == 10) ggml_build_forward_expand(g,ggml_sqr(c,sig));
        uintptr_t addr = 0x100000000ULL;
        for (auto * t : {x,residual,proj,sig,scale,out}) {
            t->data = (void *)addr;
            addr += 0x10000000ULL;
        }
        gate->data = (char *)proj->data + gate->view_offs;
        if (i == 11) out->data = gate->data;
        if (i == 12) out->data = (char *)residual->data + 8;
        if (i == 13) out->data = (char *)out->data + 4;
        std::vector<int> idx;
        for (int j=0; j<ggml_graph_n_nodes(g); ++j) {
            auto * t = ggml_graph_node(g,j);
            if (!ggml_op_is_empty(t->op) && !ggml_is_empty(t)) idx.push_back(j);
        }
        assert(ggml_graph_node(g,idx[0]) == sig);
        assert(ggml_graph_node(g,idx[1]) == scale);
        assert(ggml_graph_node(g,idx[2]) == out);
        int count = 1;
        const auto * f = ggml_metal_fusion_next(g,idx.data(),idx.size(),0,
                                               GGML_METAL_FUSION_FULL,&count);
        assert(bool(f && f->id == GGML_METAL_FUSION_MP_STREAM_INJECT) == (i < 3));
        if (i < 3) assert(count == 3);
        ggml_free(c);
    }
}
"""
