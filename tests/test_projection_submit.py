"""Verify full graph coverage, unsplit fusion groups and the pinned host patch."""

import os
import shutil
import subprocess
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

from validation.gguf import build_projection_submit as submit


class SubmitTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("clang"), "needs a C compiler")
    def test_generated_submission_loop(self):
        # Compile the actual emitted loop against a tiny host graph. Include
        # wide prompts, small weights, fused nodes and ineligible trailing cuts.
        code = """
        #include <assert.h>
        #include <stddef.h>
        #define MIN(a,b) ((a)<(b)?(a):(b))
        #define GGML_OP_MUL_MAT 1
        struct ggml_tensor {
            int op, ne[2], bytes, fused;
            struct ggml_tensor * src[2];
        };
        struct graph { int n_nodes; struct ggml_tensor * nodes[512]; };
        static int ggml_metal_fusion_max(struct graph *g,int n) {
            assert(n>=0 && n<g->n_nodes);
            return g->nodes[n]->fused;
        }
        static size_t ggml_nbytes(struct ggml_tensor *t) { return t->bytes; }
        static int next(struct graph *gf,int i0) {
            int i1=i0, n_nodes_chunk=256;
            LOOP_BODY
            return MIN(i1,gf->n_nodes);
        }
        int main(void) {
            struct graph g={.n_nodes=512};
            struct ggml_tensor plain={.fused=1}, w={.bytes=1048576}, x={.ne={0,8}};
            struct ggml_tensor product={.fused=3,.op=1,.src={&w,&x}};
            for (int i=0;i<512;i++) g.nodes[i]=&plain;
            g.nodes[63]=&product;
            assert(next(&g,0)==66);
            assert(next(&g,1)==257);
            x.ne[1]=9; assert(next(&g,0)==256);
            x.ne[1]=0; assert(next(&g,0)==256);
            x.ne[1]=1; w.bytes--; assert(next(&g,0)==256);
            w.bytes++; product.src[1]=NULL; assert(next(&g,0)==256);
            product.src[1]=&x;
            g.n_nodes=97; assert(next(&g,0)==97);
            g.n_nodes=98; assert(next(&g,0)==66);
            g.nodes[63]=&plain; g.nodes[64]=&product;
            assert(next(&g,0)==98);
        }
        """.replace("LOOP_BODY", submit.START)
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "loop"
            subprocess.run(["clang", "-std=c11", "-x", "c", "-", "-o", exe],
                           input=code, text=True, check=True)
            subprocess.run([exe], check=True)

    def test_boundaries(self):
        for size in (1, 31, 32, 63, 64, 65, 153, 256, 257, 2048, 6738):
            for mode in submit.MODES[1:]:
                for trigger in (0, 1, 3, 7, 23, 47, 63, 64, 256, None):
                    i = 0
                    groups = []
                    while i < size:
                        end = min(size, i+1+(i % 5))
                        groups.append((i, end))
                        i = end
                    starts = dict(groups)
                    batches = []
                    i = 0
                    while i < size:
                        limit = 48 if mode.endswith("Tail") and not i and size>256 else 256
                        j = i
                        while j < min(i+limit, size):
                            before = j
                            j = starts[j]
                            if (i == 0 and before < 64 and size-j >= 32
                                    and before == trigger and limit == 256):
                                break
                        batches.append((i, j))
                        i = j
                    self.assertEqual([k for a,b in batches for k in range(a,b)], list(range(size)))
                    self.assertTrue(all(a in starts for a,b in batches))
                    # Independent oracle for the first command. Group lengths
                    # vary, so the chosen boundary can overshoot the limit.
                    fixed = mode.endswith("Tail") and size > 256
                    first_limit = min(size, 48 if fixed else 256)
                    first_end = next(end for _, end in groups if end >= first_limit)
                    if (not fixed and trigger in starts and trigger < 64
                            and size - starts[trigger] >= 32):
                        first_end = starts[trigger]
                    self.assertEqual(batches[0], (0, first_end))
                    self.assertTrue(all(b-a >= 256 for a,b in batches[1:-1]))
                    if size <= 32:
                        self.assertEqual(len(batches), 1)

    def test_wrong_input(self):
        with self.assertRaises(ValueError):
            submit.patch_sources({}, "unknown")
        with self.assertRaises(ValueError):
            submit.apply({submit.CONTEXT: submit.LOOP}, "np2launch")

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044 sources")
    def test_submission_only(self):
        folder = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {}
        for name, digest in submit.HASHES.items():
            data = (folder / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        base = submit.patch_sources(raw, "control")
        for mode in submit.MODES[1:]:
            src = submit.patch_sources(raw, mode)
            self.assertEqual({k for k in src if src[k]!=base[k]}, {submit.CONTEXT})
            code = src[submit.CONTEXT]
            anchor = "if (n_cb == 1 && ctx->abort_callback == NULL && !use_capture)"
            self.assertLess(code.index(anchor), code.index("const int before = i1;"))
            self.assertIn("t->src[1]->ne[1] <= 8", code)
            self.assertIn("gf->n_nodes - i1 >= 32", code)
            self.assertIn("ggml_nbytes(t->src[0]) >= 1024u*1024u", code)
            self.assertEqual(code.count("ggml_metal_fusion_max("),
                             base[submit.CONTEXT].count("ggml_metal_fusion_max("))
