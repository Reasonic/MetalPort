"""Test the emitted memo against the pinned CPU fusion matcher, without Metal."""

from hashlib import sha256
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from validation.gguf import build_fusion_memo as memo
from validation.gguf.build_fusion_v5 import HEADER, TABLE
from validation.gguf.build_prefill import CONTEXT


class FusionMemoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.getenv("MP_TEST_METAL_SRC"):
            raise unittest.SkipTest("requires pinned b13044")
        cls.src = Path(os.environ["MP_TEST_METAL_SRC"]).resolve()
        raw = {}
        for path, expected in memo.HASHES.items():
            data = (cls.src/path).read_bytes()
            if sha256(data).hexdigest() != expected:
                raise ValueError(f"Unpinned {path}")
            raw[path] = data.decode()
        cls.base = memo.patch_sources(raw, "control")
        cls.trial = memo.patch_sources(raw, "fusionMemo")
        if cls.base != memo.build_proof.patch_sources(raw, "control"):
            raise ValueError("Unexpected control")

    def test_scope_and_ownership(self):
        self.assertEqual([k for k in self.trial if self.base[k] != self.trial[k]], [memo.HOST])
        patched = self.trial[memo.HOST]
        self.assertEqual(patched.replace(memo.SLOT, "").replace(memo.LOOKUP, "")
                         .replace(memo.SCOPED_CALL, memo.CALL), self.base[memo.HOST])
        self.assertIn("struct ggml_metal_op {" + memo.SLOT, patched)
        self.assertEqual(patched.count("ggml_metal_op_encode_impl(ctx, idx)"), 1)
        self.assertIn("int best = 1;", self.trial[TABLE])
        self.assertIn("*n_out = best;", self.trial[TABLE])
        context = self.trial[CONTEXT]
        # Asynchronous chunks and the serial path each own a separate encoder.
        self.assertEqual(context.count("ggml_metal_op_t ctx_op = ggml_metal_op_init("), 2)
        self.assertEqual(context.count("ggml_metal_op_free(ctx_op);"), 2)
        self.assertIn("dispatch_apply(n_cb", context)

    @unittest.skipUnless(os.getenv("MP_TEST_GGML_BASE"), "requires pinned CPU ggml-base")
    def test_concurrent_encoders_and_reused_graph(self):
        lib = Path(os.environ["MP_TEST_GGML_BASE"]).resolve()
        host = self.trial[memo.HOST]
        start = host.index("    const ggml_metal_fusion * can_fuse(")
        method = host[start:host.index("\n    }",start)+6]
        code = self.trial[TABLE] + HARNESS.replace("@SLOT@",memo.SLOT).replace(
            "@METHOD@",method).replace("@SCOPED_CALL@",memo.SCOPED_CALL)
        with tempfile.TemporaryDirectory() as td:
            exe = str(Path(td)/"match")
            (Path(td)/HEADER).write_text(self.trial[HEADER])
            subprocess.run(["clang++", "-std=c++17", "-pthread", "-I"+td, "-I"+str(self.src),
                            "-I"+str(self.src.parent), "-I"+str(self.src.parent.parent/"include"),
                            "-Wl,-rpath,"+str(lib.parent), str(lib), "-x", "c++", "-", "-o", exe],
                           input=code.encode(), check=True)
            subprocess.run([exe], check=True)


HARNESS = r"""
#include <cassert>
#include <thread>
// Unreachable references from unrelated fusion patterns.
ggml_metal_buffer_id ggml_metal_buffer_get_id(ggml_metal_buffer_t, const ggml_tensor *) { abort(); }
bool ggml_metal_op_mul_mat_use_mma(const ggml_tensor *) { abort(); }
bool ggml_metal_op_mul_mat_may_use_mma(const ggml_tensor *) { abort(); }

struct Encoder {
    const ggml_cgraph * gf;
    std::vector<int> idxs;
    mutable int calls = 0;
    bool use_fusion() const { return true; }
    int n_nodes() const { return idxs.size(); }
    const ggml_metal_fusion * ggml_metal_fusion_next(const ggml_cgraph * g, const int * ids,
            int n, int idx, ggml_metal_fusion_mode m, int * count) const {
        ++calls;
        return ::ggml_metal_fusion_next(g,ids,n,idx,m,count);
    }
@SLOT@
@METHOD@
};

int ggml_metal_op_encode_impl(Encoder * ctx, int idx) {
    const int calls = ctx->calls;
    int n = 0, expected_n = 0;
    const auto * expected = ggml_metal_fusion_next(ctx->gf, ctx->idxs.data(), ctx->n_nodes(),
                                                 idx, GGML_METAL_FUSION_FULL, &expected_n);
    // Hazard preflight and dispatch must get identical pointers and lengths.
    for (int j=0; j<2; ++j) {
        n = 42;
        assert(ctx->can_fuse(idx,GGML_METAL_FUSION_FULL,&n) == expected);
        assert(n == expected_n && ctx->calls == calls+1);
    }
    // Planning and unrelated nodes must bypass this slot and cannot evict it.
    ctx->can_fuse(idx,GGML_METAL_FUSION_STRUCTURAL,&n);
    ctx->can_fuse(idx+1,GGML_METAL_FUSION_FULL,&n);
    assert(ctx->calls == calls+3);
    assert(ctx->can_fuse(idx,GGML_METAL_FUSION_FULL,&n) == expected);
    assert(ctx->calls == calls+3 && n == expected_n);
    return n;
}

int encode(Encoder * ctx, int idx) {
@SCOPED_CALL@
    assert(ctx->mp_full.node == -1 && ctx->mp_full.count == 0 && !ctx->mp_full.match);
    return res;
}

int main() {
    auto * c = ggml_init({1<<20,nullptr,true});
    auto * g = ggml_new_graph_custom(c,128,false);
    auto * cols = ggml_new_tensor_2d(c, GGML_TYPE_F32, 8192, 2051);
    auto * x = ggml_transpose(c,cols);
    auto * copy = ggml_cont(c,x);
    auto * filter = ggml_new_tensor_2d(c,GGML_TYPE_F32,4,8192);
    auto * conv = ggml_ssm_conv(c,copy,filter);
    auto * out = ggml_silu(c,conv);
    ggml_build_forward_expand(g,out);
    uintptr_t address = 0x100000000ULL;
    for (auto * t : {cols,copy,filter,conv,out}) {
        t->data = (void *)address;
        address += 0x20000000ULL;
    }
    x->data = cols->data;
    std::vector<int> idxs;
    for (int i=0; i<ggml_graph_n_nodes(g); ++i) {
        if (!ggml_op_is_empty(ggml_graph_node(g,i)->op)) idxs.push_back(i);
    }
    assert(idxs.size() == 3);
    Encoder full{g,idxs};
    Encoder short_chunk{g,{idxs[0],idxs[1]}};
    // Sharing a read-only graph across command encoders must never share
    // matches. Identical start indices but different command boundaries.
    std::thread hit([&] { for (int j=0; j<2000; ++j) assert(encode(&full,0)==3); });
    std::thread miss([&] { for (int j=0; j<2000; ++j) assert(encode(&short_chunk,0)==1); });
    hit.join();
    miss.join();
    // Changing only data ownership between encodes invalidates a FULL hit.
    void * old = out->data;
    out->data = x->data;
    assert(encode(&full,0)==1);
    out->data = old;
    assert(encode(&full,0)==3);
    // Outside encoding, lookups must never use previously cached values.
    const int calls = full.calls;
    int n = 1;
    full.can_fuse(0,GGML_METAL_FUSION_FULL,&n);
    full.can_fuse(0,GGML_METAL_FUSION_FULL,&n);
    assert(full.calls == calls+2);
    ggml_free(c);
}
"""
