"""CPU verification of per-route Q4_K correction ownership and FP32 order."""

from hashlib import sha256
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from validation.gguf import build_verify_route_sums as routes
from validation.gguf.build_fusion_v5 import HEADER, TABLE


def ordered_sum(values):
    value = 0.0
    for x in values:
        value = struct.unpack("f", struct.pack("f", value+x))[0]
    return value


class RouteSumsTest(unittest.TestCase):
    def test_producer_and_consumer(self):
        # Include every multiplicity, holes, skew and partners in reverse
        # order. Cancellation makes an accidental regrouping observable.
        for ids in (list(range(32)), [0]*32, [k%8 for k in range(32)],
                    [-1,1,1,1,3,4,5,5]*4, list(range(16))+list(reversed(range(16)))):
            acts = [[None]*512 for _ in ids]
            packed = [[None]*64 for _ in ids]
            for slot, expert in enumerate(ids):
                if expert < 0:
                    continue
                matching = [i for i, other in enumerate(ids) if other == expert]
                rank = matching.index(slot)
                paired = (rank^1) < len(matching)
                peer = matching[rank^1] if paired else slot
                for group in range(32):
                    shared = [None]*16
                    for sg in range(8):
                        dest = slot if sg < 4 else peer
                        row = 16*group + 2*((rank%2)*4+sg%4 if paired else sg)
                        for lane in range(2):
                            i = row+lane
                            value = (2**24, 1, -2**24, dest, -i, 0.125, 0.5, sg)[i%8]
                            self.assertIsNone(acts[dest][i])
                            acts[dest][i] = shared[sg*2+lane] = value
                    for sg in (0,4):
                        dest = slot if sg == 0 else peer
                        row = 16*group + 8*(rank%2 if paired else sg//4)
                        owner = (row//256)*8 + (row//64%2)*4 + row//8%4
                        index = 4*owner + 2*(row//128%2) + row//32%2
                        self.assertIsNone(packed[dest][index])
                        packed[dest][index] = ordered_sum(shared[2*sg:2*sg+8])
            for slot, expert in enumerate(ids):
                if expert < 0:
                    self.assertEqual(packed[slot], [None]*64)
                    self.assertEqual(acts[slot], [None]*512)
                    continue
                for lane in range(32):
                    base = (lane%16//8)*256 + (lane%8//4)*64 + (lane%4)*8
                    expected = [ordered_sum(acts[slot][base+j:base+j+8]) for j in (0,32,128,160)]
                    k = lane%16*4
                    self.assertEqual(packed[slot][k:k+4], expected)
                    self.assertLessEqual(512 + (slot*64+k+4)*4, 8704)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC") and os.getenv("MP_TEST_GGML_BASE"),
                         "requires b13044 sources and ggml-base")
    def test_pinned_graph(self):
        src = Path(os.environ["MP_TEST_METAL_SRC"]).resolve()
        lib = Path(os.environ["MP_TEST_GGML_BASE"]).resolve()
        raw = {}
        for path, expected in routes.HASHES.items():
            data = (src/path).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[path] = data.decode()
        control, trial = [routes.patch_sources(raw, m) for m in routes.MODES]
        self.assertEqual(control, routes.build_proof.patch_sources(raw,"control"))
        self.assertEqual({k for k in trial if trial[k] != control[k]}, {routes.MV,routes.HOST})
        s = trial[routes.HOST]
        self.assertIn("ggml_nbytes(nodes[scratch]) >= 512 + 32*64*sizeof(float)",s)
        self.assertIn("max_theads_per_threadgroup(init) < 256",s)
        self.assertIn("max_theads_per_threadgroup(consume) < 64",s)
        self.assertIn("ggml_metal_op_concurrency_reset(ctx);",s[s.index("bind(init);"):s.index("bind(consume);")])
        original = control[routes.MV]
        added = routes.kernels(original)
        self.assertEqual(trial[routes.MV],original+added)
        start = original.index("        device const uint16_t * sc =",original.index("void mp_joint_dot("))
        self.assertIn(original[start:original.index("\n}",start)], added)
        self.assertIn("mp_short_product<rows>(a, gptr, y, scratch, uptr, lane)",added)
        with tempfile.TemporaryDirectory() as td:
            (Path(td)/HEADER).write_text(trial[HEADER])
            exe = str(Path(td)/"match")
            code = trial[TABLE] + GRAPH
            subprocess.run(["clang++", "-std=c++17", "-I"+td, "-I"+str(src), "-I"+str(src.parent),
                            "-I"+str(src.parent.parent/"include"), "-Wl,-rpath,"+str(lib.parent),
                            str(lib), "-x", "c++", "-", "-o", exe], input=code.encode(), check=True)
            subprocess.run([exe], check=True)


GRAPH = r"""
#include <cassert>
ggml_metal_buffer_id ggml_metal_buffer_get_id(ggml_metal_buffer_t, const ggml_tensor *) { abort(); }
bool ggml_metal_op_mul_mat_use_mma(const ggml_tensor *) { abort(); }
bool ggml_metal_op_mul_mat_may_use_mma(const ggml_tensor *) { abort(); }
int main() {
    for (int i=0; i<7; ++i) {
        auto * c = ggml_init({1<<20,nullptr,true});
        auto * g = ggml_new_graph_custom(c,128,false);
        const int n = i==2 ? 3 : 4;
        const int width = i==1 ? 1024 : 2048;
        auto * x = ggml_new_tensor_3d(c,GGML_TYPE_F32,width,1,n);
        auto * ids = ggml_new_tensor_2d(c,GGML_TYPE_I32,8,n);
        auto * wg = ggml_new_tensor_3d(c,GGML_TYPE_IQ4_XS,width,512,256);
        auto * wu = ggml_dup_tensor(c,wg);
        auto * wd = ggml_new_tensor_3d(c,GGML_TYPE_Q4_K,512,width,256);
        auto * gate = ggml_mul_mat_id(c,wg,x,ids);
        auto * up = ggml_mul_mat_id(c,wu,x,ids);
        auto * glu = ggml_swiglu_split(c,gate,up);
        auto * down = ggml_mul_mat_id(c,wd,glu,ids);
        ggml_build_forward_expand(g,down);
        uintptr_t addr = 0x100000000ULL;
        for (auto * t : {x,ids,wg,wu,wd,gate,up,glu,down}) {
            t->data = (void *)addr;
            addr += 0x20000000ULL;
        }
        if (i==3) ggml_set_output(glu);
        if (i==4) { gate->data = glu->data; up->data = down->data; }
        if (i==5) glu->data = down->data;
        if (i==6) gate->data = glu->data;
        const ggml_tensor * nodes[] = {gate,up,glu,down};
        int idx[] = {0,1,2,3};
        for (int j=0;j<4;++j) assert(ggml_graph_node(g,j)==nodes[j]);
        int count=1;
        const auto * f = ggml_metal_fusion_next(g,idx,4,0,GGML_METAL_FUSION_FULL,&count);
        assert(bool(f && f->id == GGML_METAL_FUSION_MP_JOINT) == (i<2 || i==6));
        if (count==4) {
            int slot=mp_plan_buffer(nodes);
            assert(slot==(i==6 ? 1 : 0));
            assert(ggml_nbytes(nodes[slot]) >= 8704);
        }
        ggml_free(c);
    }
}
"""
