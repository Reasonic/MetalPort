"""CPU-only verification of the Q6_K panel map and production route."""

from hashlib import sha256
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from validation.gguf import build_verify_traffic as vt
from validation.gguf.build_decode_rows import DEVICE


class VerifyTrafficTest(unittest.TestCase):
    def test_bitwise_lane_map(self):
        # Distinct bit patterns including infinities, NaN payloads and signed zero.
        for width in (1024, 1536, 2048, 4096, 16384):
            bits = [(x * 2654435761) & 0xFFFFFFFF for x in range(width*4)]
            bits[:5] = [0, 0x80000000, 0xFF800000, 0x7F800000, 0x7FC0002A]
            packed = []
            seen = set()
            for pos in range(width):
                lane, part = pos % 32, pos // 32 % 16
                k = ((pos//512)*512 + (lane%2)*256 + (lane//16)*128 +
                     ((lane//2)%8)*4 + (part%4)*32 + part//4)
                seen.add(k)
                packed.append(tuple(bits[k::width]))
            self.assertEqual(seen, set(range(width)))
            for lane in range(32):
                tid = lane // 2
                for i in range(lane % 2, width//256, 2):
                    y = i*256 + (tid//8)*128 + (tid%8)*4
                    for l in range(4):
                        for component in range(4):
                            ref = tuple(bits[y+l+32*component+j*width] for j in range(4))
                            self.assertEqual(packed[(i//2)*512+(4*l+component)*32+lane], ref)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_product_and_selector(self):
        raw = {}
        for file, expected in vt.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"])/file).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[file] = data.decode()
        base, trial, audit = [vt.patch_sources(raw, mode) for mode in vt.MODES]
        self.assertEqual(base, vt.build_proof.patch_sources(raw, "control"))
        self.assertEqual({k for k in trial if trial[k] != base[k]}, {vt.MV, vt.HOST, vt.ALLOC})
        self.assertEqual([k for k in trial if trial[k] != audit[k]], [vt.HOST])
        self.assertNotIn("MPTRACE VERIFYPANEL", trial[vt.HOST])
        self.assertIn("constexpr int mp_direct_mask = 31;", trial[vt.HOST])
        self.assertIn("(mp_direct_mask & 4) && type == GGML_TYPE_Q6_K", trial[vt.HOST])
        self.assertIn("(tsrc0 == GGML_TYPE_Q6_K) && ne00 >= 1024 && ne01 >= 8192", trial[DEVICE])
        self.assertIn('nr1 = 4;\n        suffix = "_tokens";', trial[DEVICE])
        self.assertIn("ne00 == 256 &&", trial[DEVICE])
        self.assertIn(vt.SPACE, trial[vt.ALLOC])
        self.assertIn(vt.SPACE, trial[vt.HOST])
        old = base[vt.MV]
        start = old.index("void kernel_mul_mv_q6_K_f32_tokens_impl(")
        impl = old[start:old.index("\n}", start)]
        addition = vt.kernel(old)
        for begin, end in (("            float4 sums[4]", "    device float * dst_f32"),
                           ("        const float4 total", None)):
            self.assertIn(impl[impl.index(begin):impl.index(end) if end else None], addition)
        self.assertEqual(trial[vt.MV], old + addition)
        self.assertNotIn("FC_mul_mv", addition)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC") and os.getenv("MP_TEST_GGML_BASE"),
                         "requires a CPU build of b13044")
    def test_graph_allocation(self):
        src = Path(os.environ["MP_TEST_METAL_SRC"]).resolve()
        lib = Path(os.environ["MP_TEST_GGML_BASE"]).resolve()
        code = '#include "ggml-impl.h"\n#include <cassert>\n' + vt.SPACE + r"""
int main() {
    auto * c = ggml_init({1024*1024, nullptr, true});
    auto bytes = [&](int width, int rows, int tokens) {
        auto * w = ggml_new_tensor_2d(c,GGML_TYPE_Q6_K,width,rows);
        auto * x = ggml_new_tensor_2d(c,GGML_TYPE_F32,width,tokens);
        auto * y = ggml_mul_mat(c,w,x);
        ggml_set_output(y);
        return mp_verify_panel_bytes(y);
    };
    assert(bytes(2048,248320,4) == 32768);
    assert(bytes(4096,49152,4) == 65536);
    assert(bytes(256,8192,4) == 0);
    assert(bytes(2048,248320,1) == 0);
    assert(bytes(2048,248320,8) == 0);
    assert(bytes(2048,248321,4) == 0);
    assert(bytes(1280,248320,4) == 0);
    ggml_free(c);
}
"""
        with tempfile.TemporaryDirectory() as d:
            exe = str(Path(d)/"bytes")
            subprocess.run(["clang++", "-std=c++17", "-I"+str(src.parent),
                            "-I"+str(src.parent.parent/"include"), "-Wl,-rpath,"+str(lib.parent),
                            str(lib), "-x", "c++", "-", "-o", exe], input=code.encode(), check=True)
            subprocess.run([exe], check=True)
