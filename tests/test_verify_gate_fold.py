"""Verify the short Q6 group map, ordered gate ownership and graph fallback."""

from hashlib import sha256
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from validation.gguf import build_verify_gate_fold as gate
from validation.gguf.build_decode_rows import DEVICE


class VerifyGateFoldTest(unittest.TestCase):
    def test_activation_pairs(self):
        # Paired lanes each read two tokens. Adjacent pairs gather disjoint
        # sets of sixteen coordinates and the reduction receives all four.
        seen = set()
        for lane in range(32):
            tid = lane//2
            for k in range(16):
                col = 128*(tid//8) + 4*(tid%8) + 32*(k%4) + k//4
                for token in (2*(lane%2), 2*(lane%2)+1):
                    seen.add(token*256+col)
        self.assertEqual(sorted(seen), list(range(1024)))

    def test_projection_and_mix_indices(self):
        # Tag the materialized gate matrix by its row and token. The fused
        # kernel must pass those identical values to the same FP32 FMA chain.
        for width in (64, 192, 2048):
            gate_rows = [[(t,r) for r in range(4*width)] for t in range(4)]
            reference = [gate_rows[t][x::width] for t in range(4) for x in range(width)]
            output = [None] * (4*width)
            for group in range(width//4):
                for sg in range(2):
                    first = group*4 + sg*2
                    lanes = [[[] for _ in range(2)] for _ in range(4)]
                    for stream in range(4):
                        for row in range(2):
                            w = stream*width + first + row
                            total = [token[w] for token in gate_rows]
                            for lane in range(4):
                                x = (4*lane+stream)*width + first + row
                                self.assertEqual(x, lane*4*width+w)
                                lanes[lane][row].append(total[lane])
                    for lane in range(4):
                        for row in range(2):
                            output[lane*width+first+row] = lanes[lane][row]
            self.assertEqual(output, reference)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC") and os.getenv("MP_TEST_GGML_BASE"),
                         "requires pinned b13044 source and ggml-base")
    def test_pinned_matcher(self):
        src = Path(os.environ["MP_TEST_METAL_SRC"]).resolve()
        lib = Path(os.environ["MP_TEST_GGML_BASE"]).resolve()
        raw = {}
        for path, expected in gate.HASHES.items():
            data = (src/path).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[path] = data.decode()
        base, trial = [gate.patch_sources(raw,m) for m in gate.MODES]
        self.assertEqual(base, gate.build_proof.patch_sources(raw,"control"))
        self.assertEqual({k for k in base if trial[k] != base[k]},
                         {gate.HEADER,gate.TABLE,gate.HOST,gate.MV})
        self.assertIn("ctx->mp_verify_width == 4", trial[gate.HOST])
        self.assertIn('suffix = "_tokens_halves";', base[DEVICE])
        self.assertIn("kernel_mul_mv_q6_K_f32_tokens_halves_impl<2,", base[gate.MV])
        shader = gate.kernel(base[gate.MV])
        old = base[gate.MV].split("void kernel_mul_mv_q6_K_f32_tokens_halves_impl(")[1]
        for left, right in (("float2 sums[4]", "q1 += args.nb01;"),
                            ("const float2 right =", "if (tiisg == 0)")):
            a = old.index(left)
            self.assertIn(old[a:old.index(right,a)],shader)
        self.assertEqual(shader.count("simd_sum("),1)
        self.assertLess(shader.index("yl[4*l + g]"),shader.index(gate.STREAM))
        self.assertIn("mixed[row] = fma(xv, g, mixed[row])",shader)
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            (tmp/gate.HEADER).write_text(trial[gate.HEADER])
            exe = str(tmp/"match")
            code = trial[gate.TABLE] + GRAPH
            subprocess.run(["clang++", "-std=c++17", "-I"+name, "-I"+str(src),
                            "-I"+str(src.parent), "-I"+str(src.parent.parent/"include"),
                            "-Wl,-rpath,"+str(lib.parent), str(lib), "-x", "c++", "-", "-o", exe],
                           input=code.encode(), check=True)
            subprocess.run([exe], check=True)


GRAPH = r"""
#include <cassert>
// Do not initialize a GPU for unrelated fusion checks.
ggml_metal_buffer_id ggml_metal_buffer_get_id(ggml_metal_buffer_t, const ggml_tensor *) { abort(); }
bool ggml_metal_op_mul_mat_use_mma(const ggml_tensor *) { abort(); }
bool ggml_metal_op_mul_mat_may_use_mma(const ggml_tensor *) { abort(); }
int main() {
    for (int i=0; i<12; ++i) {
        auto * c = ggml_init({1<<20,nullptr,true});
        auto * g = ggml_new_graph_custom(c,128,false);
        const int n = i==2 ? 8 : i==3 ? 2048 : 4;
        const int width = i==1 ? 512 : 2048;
        const int k = i==4 ? 512 : 256;
        const int streams = i==5 ? 2 : 4;
        auto * w = ggml_new_tensor_2d(c,i==6 ? GGML_TYPE_Q5_K : GGML_TYPE_Q6_K,k,width*streams);
        auto * lo = ggml_new_tensor_2d(c,GGML_TYPE_F32,k,n);
        auto * x = ggml_new_tensor_3d(c,GGML_TYPE_F32,width,streams,n);
        auto * mm = ggml_mul_mat(c,w,lo);
        auto * gates = ggml_reshape_3d(c,mm,width,streams,n);
        auto * y = ggml_dsv4_hc_pre_gated(c,x,gates,1.f/streams);
        ggml_build_forward_expand(g,y);
        if (i==7) ggml_set_output(mm);
        if (i==8) ggml_build_forward_expand(g,ggml_sqr(c,gates));
        uintptr_t addr=0x100000000ULL;
        for (auto * t : {w,lo,x,mm,y}) {
            t->data = (void *)addr;
            addr += 0x20000000ULL;
        }
        gates->data = mm->data;
        if (i==9) y->data = x->data;
        if (i==10) y->data = (char *)lo->data + 16;
        if (i==11) lo->nb[1] += 4;
        std::vector<int> idx;
        for (int j=0; j<ggml_graph_n_nodes(g); ++j) {
            auto * t = ggml_graph_node(g,j);
            if (!ggml_op_is_empty(t->op) && !ggml_is_empty(t)) idx.push_back(j);
        }
        assert(ggml_graph_node(g,idx[0]) == mm);
        assert(ggml_graph_node(g,idx[1]) == y);
        int count=1;
        const auto * f = ggml_metal_fusion_next(g,idx.data(),idx.size(),0,
                                                GGML_METAL_FUSION_FULL,&count);
        assert(bool(f && f->id == GGML_METAL_FUSION_MP_VERIFY_GATE)==(i<2));
        if (i<2) assert(count==2);
        if (i==3) assert(f && f->id == GGML_METAL_FUSION_MP_GATE);
        ggml_free(c);
    }
}
"""
