"""Check short replay window addressing and the real pinned ggml fusion matcher."""

from hashlib import sha256
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from validation.gguf import build_replay_fold as fold


class ReplayFoldTest(unittest.TestCase):
    def test_window_and_history(self):
        for n in range(2, 9):
            for padding in (0, 7):
                width = 137
                stride = width + padding
                data = [(i*2654435761) & 0xffffffff for i in range(stride*(n+3))]
                data[:4] = [0, 0x80000000, 0x7fc01234, 0xff800000]
                # Materialized time-major copy for the original four-tap kernel.
                reference = [data[c::stride] for c in range(width)]
                for keep in (0, 3, n+3):
                    x = data.copy()
                    out = x if not padding else [None] * (n*width)
                    history = [None] * (keep*width)
                    for c in reversed(range(width)):
                        bits = [x[j*stride+c] for j in range(n+3)]
                        for j in range(keep):
                            history[j*width+c] = bits[n+3-keep+j]
                        for t in range(n):
                            self.assertEqual(bits[t:t+4], reference[c][t:t+4])
                            out[t*width+c] = None
                    self.assertEqual(history, [reference[c][j] for j in range(n+3-keep, n+3)
                                               for c in range(width)])

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC") and os.getenv("MP_TEST_GGML_BASE"),
                         "requires pinned b13044 source and CPU ggml-base")
    def test_matcher(self):
        src = Path(os.environ["MP_TEST_METAL_SRC"]).resolve()
        lib = Path(os.environ["MP_TEST_GGML_BASE"]).resolve()
        raw = {}
        for path, expected in fold.HASHES.items():
            data = (src / path).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[path] = data.decode()
        control, trial, audit = [fold.patch_sources(raw, m) for m in fold.MODES]
        self.assertEqual(control, fold.build_proof.patch_sources(raw, "control"))
        self.assertEqual([k for k in trial if trial[k] != audit[k]], [fold.HOST])
        self.assertNotIn("MPTRACE REPLAYFOLD", trial[fold.HOST])
        self.assertIn("sumf += dot(s[i0], c[i0]);", control[fold.SSM])
        self.assertIn("sumf += dot(window, w);", trial[fold.SSM])
        self.assertIn("else                BATCH_SIZE = 2;", control[fold.HOST])
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / fold.HEADER).write_text(trial[fold.HEADER])
            exe = str(tmp / "check")
            code = trial[fold.TABLE] + GRAPH
            subprocess.run(["clang++", "-std=c++17", "-I"+td, "-I"+str(src),
                            "-I"+str(src.parent), "-I"+str(src.parent.parent/"include"),
                            "-Wl,-rpath,"+str(lib.parent), str(lib), "-x", "c++", "-", "-o", exe],
                           input=code.encode(), check=True)
            subprocess.run([exe], check=True)


GRAPH = r"""
#include <cassert>
// Unrelated fusion patterns reference these device functions. Never load
// a GPU library in the CPU matcher test and fail if one is reached.
ggml_metal_buffer_id ggml_metal_buffer_get_id(ggml_metal_buffer_t, const ggml_tensor *) { abort(); }
bool ggml_metal_op_mul_mat_use_mma(const ggml_tensor *) { abort(); }
bool ggml_metal_op_mul_mat_may_use_mma(const ggml_tensor *) { abort(); }
int main() {
    for (int mode=0; mode<12; ++mode) {
        auto * c = ggml_init({1<<20, nullptr, true});
        auto * g = ggml_new_graph_custom(c, 128, false);
        const int n = mode==2 ? 1 : mode==3 ? 9 : mode==4 ? 2048 : 4;
        const int channels = 8192;
        const int keep = mode==1 ? 3 : mode==5 ? 4 : n+3;
        auto * history = ggml_new_tensor_2d(c, GGML_TYPE_F32, channels, 3);
        auto * input = ggml_new_tensor_2d(c, GGML_TYPE_F32, channels, n);
        auto * cols = ggml_concat(c,history,input,1);
        auto * x = ggml_transpose(c,cols);
        auto * copy = ggml_cont(c,x);
        auto * tail = ggml_view_3d(c,cols,channels,keep,1,cols->nb[1],cols->nb[2],(n+3-keep)*cols->nb[1]);
        auto * dst = ggml_new_tensor_2d(c,GGML_TYPE_F32,channels,keep);
        auto * cache = ggml_cpy(c,tail,dst);
        ggml_build_forward_expand(g,cache);
        auto * filter = ggml_new_tensor_2d(c, GGML_TYPE_F32,4,channels);
        auto * conv = ggml_ssm_conv(c,copy,filter);
        auto * out = mode==6 ? ggml_sigmoid(c,conv) : ggml_silu(c,conv);
        if (mode==7) ggml_set_output(copy);
        ggml_build_forward_expand(g,out);
        if (mode==8) ggml_build_forward_expand(g,ggml_sqr(c,conv));
        uintptr_t ptr = 0x100000000ULL;
        for (auto * t : {cols,copy,filter,conv,out,dst}) {
            t->data = (void *)ptr;
            ptr += 0x10000000ULL;
        }
        x->data = cols->data;
        tail->data = (char *)cols->data + tail->view_offs;
        cache->data = dst->data;
        if (mode==9) out->data = cols->data;
        if (mode==10) out->data = (char *)cols->data + 4;
        if (mode==11) cache->data = dst->data = cols->data;
        std::vector<int> idx;
        for (int i=0; i<ggml_graph_n_nodes(g); ++i) {
            auto * t = ggml_graph_node(g,i);
            if (!ggml_op_is_empty(t->op) && !ggml_is_empty(t)) idx.push_back(i);
        }
        assert(ggml_graph_node(g,idx[1]) == cache);
        assert(ggml_graph_node(g,idx[2]) == copy);
        for (int start : {1,2}) {
            int count = 1;
            const auto * f = ggml_metal_fusion_next(g,idx.data(),idx.size(),start,
                                                   GGML_METAL_FUSION_FULL,&count);
            bool fused = f && f->id == GGML_METAL_FUSION_MP_REPLAY_FOLD;
            assert(fused == (mode==0 || mode==1 || mode==9 ||
                             (start==2 && (mode==5 || mode==11))));
            if (fused) assert(count == 5-start);
            if (mode==4 && start==2) assert(f && f->id == GGML_METAL_FUSION_MP_REPLAY_CONV);
        }
        ggml_free(c);
    }
}
"""
