"""CPU checks for long GDN prompt input sharing and dispatch isolation."""

from hashlib import sha256
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from validation.gguf import build_state_reuse as sr
from validation.gguf.build_prefill import HOST


class StateReuseTests(unittest.TestCase):
    def test_rotating_slab(self):
        # Tag each packed float4 with its device address. Exercise distinct
        # strides, every incomplete slab size and both sides of a bank wrap.
        for tokens in (1024, 1025, 1026, 1027, 2044, 2048):
            shared = [None] * 512
            reads = 0
            previous = set()
            for start in range(0, tokens, 4):
                written = set()
                for ty in (3, 0, 2, 1):
                    step = start + ty
                    if step >= tokens:
                        continue
                    for tx in range(32):
                        slot = (step & 7)*32 + tx
                        for base, stride, pos in ((11, 256, slot), (15, 384, slot + 256)):
                            self.assertNotIn(pos, written)
                            written.add(pos)
                            shared[pos] = base + tx*4 + step*stride
                            reads += 1
                self.assertFalse(written & previous)
                previous = written
                # All groups must observe the original keys and queries
                # in order after the single barrier, even on the last slab.
                for t in range(start, min(tokens, start + 4)):
                    for tx in range(32):
                        slot = (t & 7)*32 + tx
                        self.assertEqual(shared[slot], 11 + tx*4 + t*256)
                        self.assertEqual(shared[slot+256], 15 + tx*4 + t*384)
            self.assertEqual(reads, 2 * tokens * 32)

    def test_selector(self):
        code = r"""
#include <cassert>
#include <cstdio>
#include <cstring>
enum { GGML_TYPE_F32, GGML_TYPE_F16 };
const char * ggml_type_name(int) { return "f32"; }
struct Tensor { int type; int ne[3]; };
struct Node { Tensor * src[3]; };
bool shared(int ne20, int ne30, int K, int n, int key_type = GGML_TYPE_F32) {
    Tensor q{}, k{key_type}, v{0, {ne20, 1, n}};
    Node node{{&q, &k, &v}};
    const Node * op = &node;
    const int nsg = ne20/32;
    char base[256];
""" + sr.SELECT + r"""
    return strcmp(base, "kernel_gated_delta_net_f32_4_shared") == 0;
}
int main() {
    for (int t : {1024, 2044, 2048}) assert(shared(128,1,1,t));
    for (int t : {1, 4, 255, 1023}) assert(!shared(128,1,1,t));
    assert(!shared(64,1,1,2048));
    assert(!shared(128,128,1,2048));
    assert(!shared(128,1,4,2048));
    assert(!shared(128,1,1,2048,GGML_TYPE_F16));
}
"""
        with tempfile.TemporaryDirectory() as dest:
            exe = str(Path(dest)/"selector")
            subprocess.run(["clang++", "-std=c++17", "-include", "initializer_list",
                            "-x", "c++", "-", "-o", exe], input=code.encode(), check=True)
            subprocess.run([exe], check=True)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned_recurrence(self):
        raw = {}
        for path, digest in sr.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"])/path).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), digest)
            raw[path] = data.decode()
        base = sr.patch_sources(raw, "control")
        self.assertEqual(base, sr.build_proof.patch_sources(raw, "control"))
        trial = sr.patch_sources(raw, "stateReuse")
        self.assertEqual({k for k in trial if trial[k] != base[k]}, {sr.DEVICE, sr.DELTA})
        self.assertIn(sr.SELECT, trial[sr.DEVICE])
        self.assertIn("ne20/(nsg*rows), ne21, ne23, 32, nsg, 1", trial[HOST])
        kernel = trial[sr.DELTA]
        self.assertIn('host_name("kernel_gated_delta_net_f32_4_shared")', kernel)
        self.assertEqual(kernel.count(sr.SHARED), 1)
        self.assertEqual(sr.SHARED.count("threadgroup_barrier("), 1)
        self.assertIn("threadgroup float4 qk_slab[ShareInputs ? 512 : 1];", kernel)
        def active_body(s):
            return s[s.index("    const uint tx = tpitg.x;"):s.index("typedef decltype(")]
        self.assertEqual(active_body(kernel).replace(sr.SHARED, sr.ORIGINAL),
                         active_body(base[sr.DELTA]))


if __name__ == "__main__":
    unittest.main()
