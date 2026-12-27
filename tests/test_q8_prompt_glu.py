"""Validate the prompt pair against ggml graph ownership and full-tile bounds."""

from hashlib import sha256
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from validation.gguf import build_q8_prompt_glu as trial

GRAPH = r"""
#include <cassert>
#include <cstdlib>
ggml_metal_buffer_id ggml_metal_buffer_get_id(ggml_metal_buffer_t, const ggml_tensor *) { std::abort(); }
bool ggml_metal_op_mul_mat_may_use_mma(const ggml_tensor *) { std::abort(); }
bool ggml_metal_op_mul_mat_use_mma(const ggml_tensor *) { std::abort(); }

int main() {
    for (int test=0; test<14; ++test) {
        auto * ctx=ggml_init({1024*1024,nullptr,true});
        auto * gf=ggml_new_graph_custom(ctx,128,false);
        const int n=test==4 ? 2044 : test==5 ? 4 : test==2 ? 256 : 2048;
        const int k=test==2 ? 544 : 2048;
        const int m=test==3 ? 510 : test==2 ? 192 : 512;
        auto * x=ggml_new_tensor_2d(ctx, GGML_TYPE_F32,k,n);
        auto * x2=ggml_new_tensor_2d(ctx, GGML_TYPE_F32,k,n);
        auto * gate=ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0,k,m);
        auto * up=ggml_new_tensor_2d(ctx,test==6 ? GGML_TYPE_Q5_K : GGML_TYPE_Q8_0,k,m);
        auto * a=ggml_mul_mat(ctx,gate,x);
        auto * b=ggml_mul_mat(ctx,up,test==7 ? x2 : x);
        auto * out=test==8 ? ggml_geglu_split(ctx,a,b) : ggml_swiglu_split(ctx,a,b);
        if (test==1) ggml_build_forward_expand(gf,b);
        ggml_build_forward_expand(gf,out);
        if (test==9) ggml_set_output(a);
        if (test==10) ggml_build_forward_expand(gf,ggml_add(ctx,a,b));
        if (test==11) ggml_prec_set_src(a,GGML_PREC_F32,1);
        int raw[]={0,1,2};
        assert(ggml_graph_node(gf,2)==out);
        assert(ggml_graph_node(gf,0)==(test==1 ? b : a));
        uintptr_t pos=0x100000000ULL;
        for (auto * node : {x,x2,gate,up,a,b,out}) {
            node->data=reinterpret_cast<void *>(pos);
            pos+=0x10000000ULL;
        }
        if (test==12) out->data=x->data;
        if (test==13) out->data=(char *)up->data+16;
        int n_fuse=1;
        auto * f=ggml_metal_fusion_next(gf,raw,3,0,GGML_METAL_FUSION_FULL,&n_fuse);
        bool accepted=f && n_fuse==3 && ggml_metal_fusion_get_id(f)==GGML_METAL_FUSION_MP_Q8_PROMPT_GLU;
        assert(accepted==(test<3));
        ggml_free(ctx);
    }
}
"""


class Q8PromptGlu(unittest.TestCase):
    def test_pair_storage(self):
        writes = []
        for tid in range(128):
            for panel in (0, 1):
                pos = 2048 * panel + 16 * tid
                writes.extend(range(pos, pos + 16))
                self.assertEqual(pos % 2048, 32 * (tid // 2) + 16 * (tid % 2))
        self.assertEqual(sorted(writes), list(range(8192 // 2)))
        for k, m, n in ((2048, 512, 2048), (544, 192, 256), (512, 128, 320)):
            self.assertEqual((m // 64) * (n // 64) * 64 * 64, m * n)
            for col in (0, m - 64):
                for tok in (0, n - 64):
                    for tid in (0, 1, 126, 127):
                        row = (col + tid // 2) * (k // 32)
                        self.assertLess(row + k // 32 - 1, m * k // 32)
                    self.assertLess((tok + 63) * k + k - 1, n * k)
                    self.assertLess((tok + 63) * m + col + 63, n * m)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned(self):
        folder = Path(os.environ["MP_TEST_METAL_SRC"]).resolve()
        raw = {}
        for name, digest in trial.HASHES.items():
            data = (folder / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        base = trial.build_proof.patch_sources(raw, "control")
        self.assertEqual(base, trial.patch_sources(raw, "control"))
        src = trial.patch_sources(raw, "q8PromptGlu")
        self.assertEqual(
            {k for k in base if base[k] != src[k]},
            {trial.HOST, trial.HEADER, trial.TABLE, trial.MATMUL},
        )
        self.assertEqual(
            src[trial.MATMUL].replace(trial.SHADER, ""), base[trial.MATMUL]
        )
        self.assertEqual(src[trial.HOST].replace(trial.LAUNCH, ""), base[trial.HOST])
        self.assertIn("out->src[0]->src[0]", trial.LAUNCH)
        self.assertIn("out->src[1]->src[0]", trial.LAUNCH)
        self.assertEqual(trial.SHADER.count("mm.run("), 2)
        self.assertEqual(trial.SHADER.count(".store("), 1)
        self.assertIn("device float * x", trial.SHADER)
        self.assertIn("k += 32", trial.SHADER)
        self.assertIn("z / (1.0f + exp(-z))", trial.SHADER)
        if not os.getenv("MP_TEST_GGML_BASE"):
            return
        lib = Path(os.environ["MP_TEST_GGML_BASE"]).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            args = [
                "clang++",
                "-std=c++17",
                "-I" + tmp,
                "-I" + str(folder),
                "-I" + str(folder.parent),
                "-I" + str(folder.parent.parent / "include"),
            ]
            for key in (trial.HEADER, "ggml-metal-device.h", "ggml-metal-impl.h"):
                (Path(tmp) / key).write_text(src[key])
            (Path(tmp) / "ggml-metal-ops.h").write_bytes(
                (folder / "ggml-metal-ops.h").read_bytes()
            )
            subprocess.run(
                args + ["-x", "c++", "-", "-fsyntax-only"],
                input=src[trial.HOST],
                text=True,
                check=True,
                cwd=tmp,
            )
            exe = str(Path(tmp) / "matcher")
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

    def test_invalid(self):
        with self.assertRaises(ValueError):
            trial.patch_sources({}, "other")
