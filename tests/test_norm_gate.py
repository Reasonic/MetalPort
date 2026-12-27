"""CPU checks for the gated RMS trial, optionally using a pinned ggml-base."""
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from validation.gguf import build_norm_gate as ng
from validation.gguf.build_fusion_v5 import CHECK as BASE_CHECK


class NormGateTest(unittest.TestCase):
    def test_coverage(self):
        lines = ["MPTRACE NORMGATE 32 2048 1", "MPTRACE NORMGATE 32 2048 0",
                 "MPTRACE NORMGATE 32 2048 1", "MPTRACE unrelated"]
        self.assertEqual(ng.summary(lines), [{"heads": 32, "tokens": 2048, "norms": 3, "fused": 2}])
        for line in ("32 1 1", "32 2048 2", "32 2048 0 extra"):
            with self.assertRaises(ValueError):
                ng.summary(["MPTRACE NORMGATE " + line])

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044 sources")
    def test_timed_build(self):
        raw = {}
        for file, expected in ng.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / file).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[file] = data.decode()
        base = ng.patch_sources(raw, "control")
        self.assertEqual(base, ng.build_long_gate.patch_sources(raw, "longGateLaunch"))
        timed = ng.patch_sources(raw, "normGate")
        audit = ng.patch_sources(raw, "normGateAudit")
        self.assertEqual({k for k in base if base[k] != timed[k]},
                         {ng.HEADER, ng.TABLE, ng.NORM, ng.HOST})
        self.assertNotIn("MPTRACE NORMGATE", timed[ng.HOST])
        audit[ng.HOST] = audit[ng.HOST].replace(ng.AUDIT, "")
        self.assertEqual(timed, audit)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC") and os.getenv("MP_TEST_GGML_BASE"),
                         "requires ggml-base from the pinned CPU build")
    def test_graph(self):
        src = Path(os.environ["MP_TEST_METAL_SRC"]).resolve()
        lib = Path(os.environ["MP_TEST_GGML_BASE"]).resolve()
        code = ('#include "ggml-metal-fusion.h"\n#include <initializer_list>\n'
                + BASE_CHECK.split("static bool mp_residual_norm_check")[0]
                + ng.CHECK + GRAPH)
        with tempfile.TemporaryDirectory() as folder:
            test = str(Path(folder) / "eligible")
            subprocess.run(["clang++", "-std=c++17", "-I" + str(src), "-I" + str(src.parent),
                            "-I" + str(src.parent.parent / "include"), "-Wl,-rpath," + str(lib.parent),
                            str(lib), "-x", "c++", "-", "-o", test], input=code.encode(), check=True)
            subprocess.run([test], check=True)


# Real graph use counts and a simulated allocator. No data buffers are read.
GRAPH = r"""
#include <cassert>
int main() {
    for (int variant = 0; variant < 7; ++variant) {
        auto * c = ggml_init({1024*1024, nullptr, true});
        auto * g = ggml_new_graph_custom(c, 128, false);
        int tokens = variant == 1 ? 4 : 2048;
        auto * x = ggml_new_tensor_3d(c, GGML_TYPE_F32, 128, 32, tokens);
        auto * z = ggml_new_tensor_3d(c, GGML_TYPE_F32, 128, 32, tokens);
        auto * gamma = ggml_new_tensor_1d(c, GGML_TYPE_F32, 128);
        auto * n = ggml_rms_norm(c, x, 1e-6f);
        auto * scaled = ggml_mul(c, n, gamma);
        auto * sig = variant == 2 ? ggml_silu(c, z) : ggml_sigmoid(c, z);
        auto * out = ggml_mul(c, scaled, sig);
        ggml_build_forward_expand(g, out);
        if (variant == 3) ggml_build_forward_expand(g, ggml_add(c, scaled, x));
        uintptr_t address = 0x100000000ULL;
        for (auto * t : {x, z, gamma, n, scaled, sig, out}) {
            t->data = reinterpret_cast<void *>(address);
            address += 0x10000000ULL;
        }
        if (variant == 4) out->data = z->data;
        if (variant == 5) z->nb[2] += 4;
        if (variant == 6) z->nb[2] *= 3;
        const ggml_tensor * nodes[] = {n, scaled, sig, out};
        int indices[] = {0,1,2,3};
        for (int i = 0; i < 4; ++i) assert(ggml_graph_node(g,i) == nodes[i]);
        assert(mp_norm_gate_check(nullptr, nodes, g, indices, 0, GGML_METAL_FUSION_FULL)
               == (variant == 0 || variant == 6));
        ggml_free(c);
    }
}
"""
