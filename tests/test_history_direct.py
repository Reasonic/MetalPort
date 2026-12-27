"""Check direct replay windows and eligibility against pinned GGML on CPU."""

from hashlib import sha256
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from validation.gguf import build_history_direct as direct


class HistoryDirectTest(unittest.TestCase):
    def test_window_and_tail_bits(self):
        width = 137
        for n in (64, 65, 2044, 2048):
            for stride in (width, width+12):
                seeds = (0, 0x80000000, 0x7fc01234, 0xff800000)
                history = list(range(width*3))
                values = [(i*2654435761) & 0xffffffff for i in range(stride*n)]
                values[-stride:-stride+4] = seeds
                reference = history.copy()
                for t in range(n):
                    reference.extend(values[t*stride:t*stride+width])
                for c in (0, 1, 2, 3, 127, 128, width-1):
                    column = reference[c::width]
                    for start in range(0, n, 8):
                        if start:
                            window = [values[(start-3+j)*stride+c] for j in range(3)]
                        else:
                            window = history[c::width]
                            cache = [values[(n-3+j)*stride+c] for j in range(3)]
                            self.assertEqual(cache, column[-3:])
                        for i in range(start, min(n, start+8)):
                            window = window[-3:] + [values[i*stride+c]]
                            self.assertEqual(window, column[i:i+4])

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC") and os.getenv("MP_TEST_GGML_BASE"),
                         "requires pinned b13044 source and CPU ggml-base")
    def test_matcher(self):
        src = Path(os.environ["MP_TEST_METAL_SRC"]).resolve()
        lib = Path(os.environ["MP_TEST_GGML_BASE"]).resolve()
        raw = {}
        for path, expected in direct.HASHES.items():
            data = (src / path).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[path] = data.decode()
        control, trial = [direct.patch_sources(raw, m) for m in direct.MODES]
        self.assertEqual(control, direct.build_proof.patch_sources(raw, "control"))
        for expr in ("const float v = dot(window, weights);", "v/(1.0f + exp(-v));"):
            self.assertIn(expr, control[direct.SSM])
            self.assertIn(expr, direct.SHADER)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / direct.HEADER).write_text(trial[direct.HEADER])
            exe = str(tmp / "check")
            subprocess.run(["clang++", "-std=c++17", "-I"+td, "-I"+str(src),
                            "-I"+str(src.parent), "-I"+str(src.parent.parent/"include"),
                            "-Wl,-rpath,"+str(lib.parent), str(lib), "-x", "c++", "-", "-o", exe],
                           input=(trial[direct.TABLE]+GRAPH).encode(), check=True)
            subprocess.run([exe], check=True)


GRAPH = r"""
#include <cassert>
ggml_metal_buffer_id ggml_metal_buffer_get_id(ggml_metal_buffer_t, const ggml_tensor *) { abort(); }
bool ggml_metal_op_mul_mat_use_mma(const ggml_tensor *) { abort(); }
bool ggml_metal_op_mul_mat_may_use_mma(const ggml_tensor *) { abort(); }
int main() {
    for (int mode=0; mode<17; ++mode) {
        auto * c = ggml_init({1<<20, nullptr, true});
        auto * g = ggml_new_graph_custom(c, 128, false);
        const int n = mode==1 ? 2044 : mode==2 ? 65 : mode==4 ? 4 : 2048;
        const int channels = mode==2 ? 137 : 8192;
        const int keep = mode==5 ? n+3 : 3;
        auto * state = ggml_new_tensor_2d(c,GGML_TYPE_F32,channels,n+3);
        auto * ids = ggml_new_tensor_1d(c,GGML_TYPE_I32,3);
        auto * history = ggml_get_rows(c,state,ids);
        auto * projection = ggml_new_tensor_3d(c, GGML_TYPE_F32,mode==1 ? channels : 12288,n,1);
        auto * input = ggml_view_3d(c,projection,channels,n,1,projection->nb[1],projection->nb[2],0);
        auto * cols = ggml_concat(c,history,input,1);
        auto * x = ggml_transpose(c,cols);
        auto * copy = ggml_cont(c,x);
        auto * tail = ggml_view_3d(c,cols,channels,keep,1,cols->nb[1],cols->nb[2],
                                  (n+3-keep-(mode==6))*cols->nb[1]);
        auto * dst = ggml_view_3d(c,state,channels,keep,1,state->nb[1],state->nb[2],0);
        auto * cache = ggml_cpy(c,tail,dst);
        ggml_build_forward_expand(g,cache);
        auto * filter = ggml_new_tensor_2d(c, GGML_TYPE_F32,4,channels);
        auto * conv = ggml_ssm_conv(c,copy,filter);
        auto * out = mode==7 ? ggml_sigmoid(c,conv) : ggml_silu(c,conv);
        if (mode==8) ggml_set_output(cols);
        if (mode==9) ggml_set_output(copy);
        ggml_build_forward_expand(g,out);
        if (mode==10) ggml_build_forward_expand(g,ggml_sqr(c,tail));
        if (mode==11) ggml_build_forward_expand(g,ggml_sqr(c,x));
        uintptr_t ptr = 0x100000000ULL;
        for (auto * t : {history,projection,cols,copy,filter,conv,out,state}) {
            t->data = (void *)ptr;
            ptr += 0x10000000ULL;
        }
        x->data = cols->data;
        tail->data = (char *)cols->data + tail->view_offs;
        input->data = projection->data;
        cache->data = dst->data = state->data;
        if (mode==3) out->data = cols->data; // elided storage
        if (mode==12) out->data = input->data;
        if (mode==13) out->data = (char *)history->data + 4;
        if (mode==14) out->data = cache->data;
        if (mode==15) cache->data = history->data;
        if (mode==16) input->data = (char *)input->data + 1;
        std::vector<int> idx;
        for (int i=0; i<ggml_graph_n_nodes(g); ++i) {
            auto * t = ggml_graph_node(g,i);
            if (!ggml_op_is_empty(t->op) && !ggml_is_empty(t)) idx.push_back(i);
        }
        assert(idx.size()>=6 && ggml_graph_node(g,idx[1])==cols);
        for (auto phase : {GGML_METAL_FUSION_STRUCTURAL,GGML_METAL_FUSION_FULL}) {
            int count = 1;
            const auto * f = ggml_metal_fusion_next(g,idx.data(),idx.size(),1,phase,&count);
            bool fused = f && f->id == GGML_METAL_FUSION_MP_HISTORY_DIRECT;
            bool expected = mode<4 || (mode>=12 && phase==GGML_METAL_FUSION_STRUCTURAL);
            if (fused != expected) { fprintf(stderr,"failed mode %d phase %d\n",mode,phase); return 1; }
            if (fused) assert(count==5);
        }
        ggml_free(c);
    }
}
"""
