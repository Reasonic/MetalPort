"""CPU checks for the two-dispatch FP32 residual input and its replacement."""

import ctypes
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from validation.gguf import build_stream_fold as trial


# Use the full generated matcher with real ggml graph-use accounting.
# This branch needs neither Metal buffers nor matrix capability queries.
GRAPH = r"""
#include <cassert>
#include <cstdlib>
ggml_metal_buffer_id ggml_metal_buffer_get_id(ggml_metal_buffer_t, const ggml_tensor *) { std::abort(); }
bool ggml_metal_op_mul_mat_may_use_mma(const ggml_tensor *) { std::abort(); }
bool ggml_metal_op_mul_mat_use_mma(const ggml_tensor *) { std::abort(); }

int main() {
    for (int variant = 0; variant < 12; ++variant) {
        auto * c = ggml_init({1024*1024, nullptr, true});
        auto * g = ggml_new_graph_custom(c,128,false);
        int w = variant == 4 ? 2047 : 2048;
        int rows = variant == 3 ? 4 : 2048;
        auto * x = ggml_new_tensor_2d(c,GGML_TYPE_F32,w,rows);
        auto * skip = ggml_new_tensor_2d(c,GGML_TYPE_F32,w,rows);
        auto * scores = ggml_new_tensor_2d(c,GGML_TYPE_F32,variant == 5 ? w : 1,rows);
        auto * gate = variant == 6 ? ggml_silu(c,scores) : ggml_sigmoid(c,scores);
        auto * weighted = ggml_mul(c,x,gate);
        auto * out = variant == 7 ? ggml_add(c,weighted,skip) : ggml_add(c,skip,weighted);
        ggml_build_forward_expand(g,out);
        if (variant == 8) ggml_build_forward_expand(g,ggml_add(c,weighted,x));
        if (variant == 9) ggml_set_output(weighted);
        int raw[] = {0,1,2};
        assert(ggml_graph_node(g,1)==weighted && ggml_graph_node(g,2)==out);
        auto matches = [&](ggml_metal_fusion_mode mode) {
            int n = 1;
            auto * f = ggml_metal_fusion_next(g,raw,3,1,mode,&n);
            return f && n==2 && ggml_metal_fusion_get_id(f)==GGML_METAL_FUSION_MP_STREAM_FOLD;
        };
        assert(matches(GGML_METAL_FUSION_STRUCTURAL) == (variant<3 || variant>=10));
        uintptr_t p=0x100000000ULL;
        for (auto * t : {x,skip,scores,gate,weighted,out}) {
            t->data=reinterpret_cast<void *>(p);
            p+=0x10000000ULL;
        }
        if (variant==1) out->data=x->data;
        if (variant==2) out->data=skip->data;
        if (variant==10) out->data=gate->data;
        if (variant==11) out->data=(char *)x->data+16;
        assert(matches(GGML_METAL_FUSION_FULL)==(variant<3));
        ggml_free(c);
    }
}
"""


class StreamFold(unittest.TestCase):
    def test_mapping_rounding_and_exact_alias(self):
        def f32(x):
            return ctypes.c_float(x).value

        # Multiplying an adjacent pair straddling 1 rounds to 1 before
        # adding -1. A fused multiply-add would instead return -2**-46.
        gate = 1 - 2**-23
        x = [1 + 2**-23] + [f32((i - 6) / 127) for i in range(1, 512)]
        skip = [-1.0] + [f32((31 - i) / 323) for i in range(1, 512)]
        expected = [f32(s + f32(v * gate)) for s, v in zip(skip, x)]
        self.assertNotEqual(expected[0], f32(skip[0] + x[0] * gate))
        for alias in (None, "x", "skip"):
            a, b = x.copy(), skip.copy()
            out = a if alias == "x" else b if alias == "skip" else [None] * 512
            for base in range(0, 512, 128):
                tmp = [f32(a[base + i] * gate) for i in range(128)]
                for tid in range(128):
                    peer = tid ^ 64
                    out[base + peer] = f32(b[base + peer] + tmp[peer])
            self.assertEqual(expected, out)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned(self):
        folder = Path(os.environ["MP_TEST_METAL_SRC"]).resolve()
        raw = {}
        for name, digest in trial.HASHES.items():
            data = (folder / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        base = trial.patch_sources(raw, "control")
        self.assertEqual(base, trial.build_proof.patch_sources(raw, "control"))
        src = trial.patch_sources(raw, "streamFold")
        self.assertEqual(
            {k for k in base if src[k] != base[k]},
            {trial.HEADER, trial.TABLE, trial.HOST, trial.NORM},
        )
        self.assertIn("MP_STREAM_FOLD %d %d", src[trial.HOST])
        self.assertIn("tid ^ 64u", src[trial.NORM])
        self.assertIn(
            "mem_flags::mem_threadgroup | mem_flags::mem_device", src[trial.NORM]
        )
        if not os.getenv("MP_TEST_GGML_BASE"):
            return
        lib = Path(os.environ["MP_TEST_GGML_BASE"]).resolve()
        args = [
            "clang++",
            "-std=c++17",
            "-I" + str(folder),
            "-I" + str(folder.parent),
            "-I" + str(folder.parent.parent / "include"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for key in (trial.HEADER, "ggml-metal-device.h", "ggml-metal-impl.h"):
                (Path(tmp) / key).write_text(src[key])
            (Path(tmp) / "ggml-metal-ops.h").write_bytes(
                (folder / "ggml-metal-ops.h").read_bytes()
            )
            args.insert(2, "-I" + tmp)
            subprocess.run(
                args + ["-x", "c++", "-", "-fsyntax-only"],
                input=src[trial.HOST],
                text=True,
                check=True,
                cwd=tmp,
            )
            exe = str(Path(tmp) / "graph")
            subprocess.run(
                args
                + [
                    str(lib),
                    "-Wl,-rpath," + str(lib.parent),
                    "-x",
                    "c++",
                    "-",
                    "-o",
                    exe,
                ],
                input=src[trial.TABLE] + GRAPH,
                text=True,
                check=True,
                cwd=tmp,
            )
            subprocess.run([exe], check=True, cwd=tmp)

    def test_unknown(self):
        with self.assertRaises(ValueError):
            trial.patch_sources({}, "other")
