"""Check interleaved FP32 gate indexing, rounding boundaries and ownership."""

from ctypes import c_float
from hashlib import sha256
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from validation.gguf import build_strided_sigmoid as trial

GRAPH = r"""
#include <cassert>
#include <cstdlib>
ggml_metal_buffer_id ggml_metal_buffer_get_id(ggml_metal_buffer_t, const ggml_tensor *) { std::abort(); }
bool ggml_metal_op_mul_mat_may_use_mma(const ggml_tensor *) { std::abort(); }
bool ggml_metal_op_mul_mat_use_mma(const ggml_tensor *) { std::abort(); }

int main() {
    for (int test=0; test<17; ++test) {
        auto * c=ggml_init({1024*1024,nullptr,true});
        auto * g=ggml_new_graph_custom(c,128,false);
        int w = test==2 ? 128 : test==4 ? 192 : 256;
        int heads = test==2 ? 7 : 16;
        int rows = test==2 ? 257 : test==5 ? 4 : 2048;
        int pitch = test==6 ? w : test==2 ? 3*w : 2*w;
        auto * full=ggml_new_tensor_2d(c,GGML_TYPE_F32,pitch*heads,rows);
        auto * gate=ggml_view_3d(c,full,w,heads,rows,pitch*4,pitch*heads*4,(pitch-w)*4);
        auto * copy=ggml_cont_2d(c,gate,w*heads,rows);
        auto * sig=test==7 ? ggml_silu(c,copy) : ggml_sigmoid(c,copy);
        auto * value=ggml_new_tensor_2d(c,GGML_TYPE_F32,w*heads,rows);
        auto * out=test==8 ? ggml_mul(c,sig,value) : ggml_mul(c,value,sig);
        ggml_build_forward_expand(g,out);
        if (test==9) ggml_set_output(copy);
        if (test==10) ggml_set_output(sig);
        if (test==11) ggml_build_forward_expand(g,ggml_dup(c,sig));
        if (test==12) ggml_build_forward_expand(g,ggml_dup(c,copy));
        uintptr_t at=0x100000000ULL;
        for (auto * t : {full,copy,sig,value,out}) {
            t->data=reinterpret_cast<void *>(at);
            at+=0x10000000ULL;
        }
        gate->data=(char *)full->data+gate->view_offs;
        if (test==1) out->data=value->data;
        if (test==3) out->data=sig->data;
        if (test==13) out->data=(char *)value->data+16;
        if (test==14) out->data=gate->data;
        if (test==15) gate->data=(char *)gate->data+4;
        if (test==16) gate->nb[2]-=16;
        int ids[]={1,2,3};
        assert(ggml_graph_node(g,1)==copy && ggml_graph_node(g,3)==out);
        int length=0;
        const auto * f=ggml_metal_fusion_next(g,ids,3,0,GGML_METAL_FUSION_FULL,&length);
        bool match=f && length==3 && ggml_metal_fusion_get_id(f)==GGML_METAL_FUSION_MP_STRIDED_SIGMOID;
        if (match != (test<4)) { std::fprintf(stderr,"graph test %d matched=%d\n",test,int(match)); return 1; }
        ggml_free(c);
    }
}
"""


class StridedSigmoid(unittest.TestCase):
    def test_mapping_and_rounding(self):
        def f32(x):
            return c_float(x).value

        def denominator(x):
            return f32(1 + f32(math.exp(-x)))

        differs = False
        for width, heads, rows, stride, tail in (
            (256, 16, 2048, 512, 0),
            (128, 7, 257, 384, 16),
            (384, 3, 2044, 400, 4),
        ):
            rowstride = stride * heads + tail
            for row in (0, 1, rows - 1):

                def source(index):
                    return f32((index % 239 - 117) / 11)

                values = [f32((i % 17 - 6) / 7) for i in range(width * heads)]
                expected = []
                for i, value in enumerate(values):
                    pos = row * rowstride + stride * (i // width) + (i % width)
                    d = denominator(source(pos))
                    ref = f32(value * f32(1 / d))
                    expected.append(ref)
                    differs |= ref != f32(value / d)
                received = set()
                for head in range(heads):
                    for tile in range(width // 128):
                        base = row * (rowstride // 4) + head * (stride // 4) + tile * 32
                        dst = (row * heads + head) * (width // 4) + tile * 32
                        sig = [
                            [
                                f32(1 / denominator(source((base + lane) * 4 + j)))
                                for j in range(4)
                            ]
                            for lane in range(32)
                        ]
                        for lane in range(32):
                            peer = lane ^ 16
                            for j in range(4):
                                local = (dst + peer) * 4 + j - row * width * heads
                                self.assertNotIn(local, received)
                                received.add(local)
                                values[local] = f32(values[local] * sig[peer][j])
                self.assertEqual(values, expected)
        self.assertTrue(differs)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires b13044")
    def test_pinned(self):
        folder = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {}
        for k, d in trial.HASHES.items():
            data = (folder / k).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), d)
            raw[k] = data.decode()
        base = trial.build_proof.patch_sources(raw, "control")
        self.assertEqual(trial.patch_sources(raw, "control"), base)
        src = trial.patch_sources(raw, "stridedSigmoid")
        self.assertEqual(src[trial.HOST].replace(trial.LAUNCH, ""), base[trial.HOST])
        self.assertEqual(src[trial.NORM], base[trial.NORM] + trial.SHADER)
        self.assertIn("simd_shuffle_xor(sig", trial.SHADER)
        self.assertIn("1 / (1 + exp(-x))", (folder / "kernels/unary.metal").read_text())
        with self.assertRaises(ValueError):
            trial.patch_sources(raw, "other")
        with tempfile.TemporaryDirectory() as td:
            args = [
                "clang++",
                "-std=c++17",
                "-I" + td,
                "-I" + str(folder),
                "-I" + str(folder.parent),
                "-I" + str(folder.parent.parent / "include"),
            ]
            for k in ("ggml-metal-device.h", trial.HEADER, "ggml-metal-impl.h"):
                (Path(td) / k).write_text(src[k])
            (Path(td) / "ggml-metal-ops.h").write_bytes(
                (folder / "ggml-metal-ops.h").read_bytes()
            )
            subprocess.run(
                args + ["-x", "c++", "-", "-fsyntax-only"],
                input=src[trial.HOST],
                text=True,
                cwd=td,
                check=True,
            )
            if os.getenv("MP_TEST_GGML_BASE"):
                lib = Path(os.environ["MP_TEST_GGML_BASE"]).resolve()
                exe = str(Path(td) / "matcher")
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
                    cwd=td,
                    check=True,
                )
                subprocess.run([exe], cwd=td, check=True)
