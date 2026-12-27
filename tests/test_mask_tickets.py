"""Dense scatter parity and real single-owner graph checks for maskTickets."""

from hashlib import sha256
import os
from pathlib import Path
from random import Random
import subprocess
import tempfile
import unittest

from validation.gguf import build_mask_tickets as proof

GRAPH = r"""
int main() {
    for (int test = 0; test < 17; ++test) {
        auto * ctx = ggml_init({1024*1024, nullptr, true});
        auto * gf = ggml_new_graph_custom(ctx,128,false);
        int rows = test == 4 ? 4 : test == 2 ? 256 : 2048;
        int kv = test == 3 ? 4096 : test == 5 ? 65536 : 16384;
        int cap = test == 6 ? 512 : test == 7 ? 4097 : 2051;
        auto * mask=ggml_new_tensor_1d(ctx,GGML_TYPE_F16,kv);
        auto * picks=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,512,rows);
        auto * score=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,kv/4,rows);
        auto * blocks=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,4,kv/4);
        auto * extra=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,3,rows);
        auto * sel=ggml_top_k_mask(ctx,mask,picks,score,blocks,extra);
        auto * view=test==1 ? sel : ggml_reshape_4d(ctx,sel,kv,rows,1,1);
        auto * q=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,256,rows,test==8?8:16,1);
        auto * k=ggml_new_tensor_4d(ctx,GGML_TYPE_F16,256,kv,2,1);
        auto * v=ggml_new_tensor_4d(ctx,GGML_TYPE_F16,256,kv,2,1);
        auto * fa=ggml_flash_attn_ext(ctx,q,k,v,view,1.0f,0.0f,test==9?1.0f:0.0f);
        ggml_flash_attn_ext_set_n_kv_max(fa,cap);
        ggml_build_forward_expand(gf,fa);
        int last=gf->n_nodes-1;
        if (test==10) ggml_set_output(view);
        if (test==11) ggml_set_output(sel);
        if (test==12) ggml_build_forward_expand(gf,ggml_dup(ctx,view));
        if (test==13) ggml_build_forward_expand(gf,ggml_dup(ctx,sel));
        uintptr_t at=0x100000000ULL;
        for (auto * t : {mask,picks,score,blocks,extra,sel,q,k,v,fa}) {
            t->data=reinterpret_cast<void *>(at);
            at+=0x10000000ULL;
        }
        if (test==14) sel->data=score->data;
        if (test==15) sel->data=(char *)sel->data+2;
        view->data=sel->data;
        int actual=mp_mask_capacity(gf,0,last,test==16 ? 8255 : 8256);
        assert(actual==(test<3 ? cap : 0));
        ggml_free(ctx);
    }
}
"""


class MaskTickets(unittest.TestCase):
    def test_stable_deduplicated_positions(self):
        rng = Random(3247)
        for n, cap in [(4160, 2051), (16384, 2051), (32768, 4096), (65535, 1024)]:
            mask = [
                rng.choice(
                    [0, 0x8000, 0x0001, 0x7BFF, 0xFBFF, 0xEF34, 0x7C00, 0xFC00, 0xFE4A]
                )
                for _ in range(n)
            ]
            blocks = [
                [rng.randrange(-5, n + 6) for _ in range(4)] for _ in range(n // 4)
            ]
            blocks[0] = [-1, n - 1, n - 1, n]
            scores = [
                rng.choice([1.0, float("inf"), float("-inf"), float("nan")])
                for _ in blocks
            ]
            for length in (0, 1, 512, len(blocks)):
                picks = [rng.randrange(-2, len(blocks) + 2) for _ in range(length)]
                extra = [-1, n - 1, n] if length else []
                dense = [0xFC00] * n
                for pick in picks:
                    if 0 <= pick < len(scores) and scores[pick] > float("-inf"):
                        for cell in blocks[pick]:
                            if 0 <= cell < n:
                                dense[cell] = mask[cell]
                for cell in extra:
                    if 0 <= cell < n:
                        dense[cell] = mask[cell]
                expected = [
                    i | (v << 16) for i, v in enumerate(dense) if v & 0x7C00 != 0x7C00
                ][:cap]
                padded = (cap + 31) & ~31
                expected.extend([0xFFFFFFFF] * (padded - len(expected)))
                words = [0] * ((n + 31) // 32)
                work = list(range(len(picks) + len(extra)))
                rng.shuffle(work)
                for i in work:
                    if i < len(picks):
                        p = picks[i]
                        if p < 0 or p >= len(scores) or not scores[p] > float("-inf"):
                            continue
                        cells = blocks[p]
                    else:
                        cells = [extra[i - len(picks)]]
                    for cell in cells:
                        if 0 <= cell < n and mask[cell] & 0x7C00 != 0x7C00:
                            words[cell // 32] |= 1 << (cell % 32)
                spans = [
                    range(t * len(words) // 256, (t + 1) * len(words) // 256)
                    for t in range(256)
                ]
                counts = [sum(words[i].bit_count() for i in span) for span in spans]
                totals = [sum(counts[i : i + 32]) for i in range(0, 256, 32)]
                out = [None] * padded
                for t, span in enumerate(spans):
                    cursor = sum(totals[: t // 32]) + sum(counts[t // 32 * 32 : t])
                    for w in span:
                        bits = words[w]
                        while bits and cursor < cap:
                            cell = 32 * w + (bits & -bits).bit_length() - 1
                            self.assertIsNone(out[cursor])
                            out[cursor] = cell | (mask[cell] << 16)
                            bits &= bits - 1
                            cursor += 1
                    for i in range(min(sum(totals), cap) + t, padded, 256):
                        self.assertIsNone(out[i])
                        out[i] = 0xFFFFFFFF
                self.assertEqual(out, expected)
                self.assertLessEqual(padded * 4, n * 2)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires b13044")
    def test_pinned(self):
        folder = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {}
        for k, d in proof.HASHES.items():
            data = (folder / k).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), d)
            raw[k] = data.decode()
        base = proof.build_proof.patch_sources(raw, "control")
        self.assertEqual(proof.patch_sources(raw, "control"), base)
        trial = proof.patch_sources(raw, "maskTickets")
        self.assertEqual(
            {k for k in base if base[k] != trial[k]}, {proof.HOST, proof.MISC}
        )
        self.assertEqual(trial[proof.MISC], base[proof.MISC] + proof.SHADER)
        self.assertIn(proof.CONSUME + "if (use_sparse)", trial[proof.HOST])
        self.assertIn(
            "ctx->node(idx+1)->op == GGML_OP_FLASH_ATTN_EXT", trial[proof.HOST]
        )
        self.assertIn("bid_idx = bid_src3;", trial[proof.HOST])
        self.assertIn("GGML_ASSERT(mp_packed)", trial[proof.HOST])
        with self.assertRaises(ValueError):
            proof.patch_sources(raw, "other")
        with tempfile.TemporaryDirectory() as td:
            args = [
                "clang++",
                "-std=c++17",
                "-I" + td,
                "-I" + str(folder),
                "-I" + str(folder.parent),
                "-I" + str(folder.parent.parent / "include"),
            ]
            for k in (
                "ggml-metal-device.h",
                "ggml-metal-fusion.h",
                "ggml-metal-impl.h",
            ):
                (Path(td) / k).write_text(trial[k])
            (Path(td) / "ggml-metal-ops.h").write_bytes(
                (folder / "ggml-metal-ops.h").read_bytes()
            )
            host = trial[proof.HOST]
            subprocess.run(
                args + ["-x", "c++", "-", "-fsyntax-only"],
                input=host,
                text=True,
                cwd=td,
                check=True,
            )
            if os.getenv("MP_TEST_GGML_BASE"):
                lib = Path(os.environ["MP_TEST_GGML_BASE"]).resolve()
                code = (
                    host[: host.index("static ggml_metal_buffer_id")]
                    + proof.CHECK
                    + GRAPH
                )
                exe = str(Path(td) / "mask")
                subprocess.run(
                    args
                    + [
                        str(folder / "ggml-metal-tuning.cpp"),
                        str(lib),
                        "-Wl,-rpath," + str(lib.parent),
                        "-x",
                        "c++",
                        "-",
                        "-o",
                        exe,
                    ],
                    input=code,
                    text=True,
                    cwd=td,
                    check=True,
                )
                subprocess.run([exe], cwd=td, check=True)
