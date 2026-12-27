"""CPU checks of replay cache write coverage and the pinned fusion callback."""

from hashlib import sha256
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from validation.gguf import build_skip_transfer as trial


def pinned():
    raw = {}
    for name, digest in trial.HASHES.items():
        data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError("Expected b13044")
        raw[name] = data.decode()
    return raw


class SkipTransferTest(unittest.TestCase):
    def test_every_word_once(self):
        # A 128-element head has 32 four-component rows and 32 lanes.
        for tokens, keys, heads in ((2, 4, 8), (4, 16, 32), (8, 2, 2)):
            kk, vv, gb = [], [], []
            for t in range(tokens):
                for h in range(heads):
                    p = t*heads + h
                    for row in range(0, 128, 4):
                        for tx in range(32):
                            if not row and h < keys:
                                kk.append((t*keys+h)*32+tx)
                            if not tx:
                                vv.append(p*32+row//4)
                                if not row:
                                    gb.append(p)
            self.assertEqual(kk, list(range(keys*tokens*32)))
            self.assertEqual(vv, list(range(heads*tokens*32)))
            self.assertEqual(gb, list(range(heads*tokens)))

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_only_replay_changes(self):
        raw = pinned()
        base, candidate, audit = [trial.patch_sources(raw, m) for m in trial.MODES]
        self.assertEqual(base, trial.build_proof.patch_sources(raw, "control"))
        self.assertEqual({k for k in base if base[k] != candidate[k]},
                         {trial.HEADER, trial.TABLE, trial.DELTA, trial.HOST})
        self.assertNotIn("MPTRACE REPLAYSTORE", candidate[trial.HOST])
        self.assertEqual([k for k in audit if audit[k] != candidate[k]], [trial.HOST])
        before = base[trial.DELTA]
        addition = trial.specialized(before)
        self.assertEqual(candidate[trial.DELTA], before + addition)
        self.assertEqual(addition.count("{"), addition.count("}"))
        self.assertNotIn("FC_gated_delta_net", addition)
        self.assertEqual(addition.count("save_k["), 1)
        self.assertEqual(addition.count("save_v["), 1)
        self.assertIn("if (args.keep)", addition)
        restored = addition.replace(trial.STORE, "")
        loop = "        for (int t = 0; t < args.ne22; ++t) {"
        self.assertIn(restored[restored.index(loop):restored.index("\n\n    }\n#undef S_v")], before)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC") and os.getenv("MP_TEST_GGML_BASE"),
                         "requires ggml-base from the pinned CPU build")
    def test_real_graph_eligibility(self):
        src = Path(os.environ["MP_TEST_METAL_SRC"]).resolve()
        lib = Path(os.environ["MP_TEST_GGML_BASE"]).resolve()
        table = trial.patch_sources(pinned(), "skipTransfer")[trial.TABLE]
        code = '#include "ggml-metal-fusion.h"\n#include <algorithm>\n'
        for name in ("mp_overlaps", "ggml_metal_fusion_check_gdn_cache", "mp_replay_store_check"):
            i = table.index("static bool " + name + "(")
            code += table[i:table.index("\n}", i)+2] + "\n"
        with tempfile.TemporaryDirectory() as folder:
            test = str(Path(folder) / "replay")
            subprocess.run(["clang++", "-std=c++17", "-I" + str(src), "-I" + str(src.parent),
                            "-I" + str(src.parent.parent / "include"), "-Wl,-rpath," + str(lib.parent),
                            str(lib), "-x", "c++", "-", "-o", test], input=(code + GRAPH).encode(), check=True)
            subprocess.run([test], check=True)


GRAPH = r"""
#include <cassert>
int main() {
    ggml_context * c = ggml_init({1024*1024, nullptr, true});
    uintptr_t next = 0x100000000ULL;
    auto allocate = [&](ggml_tensor * t) {
        t->data = reinterpret_cast<void *>(next);
        next += 0x1000000;
        return t;
    };
    auto tensor = [&](int w, int h, int t) {
        return allocate(ggml_new_tensor_3d(c, GGML_TYPE_F32, w, h, t));
    };
    auto * q = tensor(128,16,4);
    auto * k = tensor(128,16,4);
    auto * v = tensor(128,32,4);
    auto * g = tensor(1,32,4);
    auto * b = tensor(1,32,4);
    auto * s = tensor(128,128,32);
    auto * nr = allocate(ggml_new_tensor_1d(c, GGML_TYPE_I32, 1));
    auto * op = allocate(ggml_gated_delta_net_ext(c,q,k,v,g,b,s,tensor(128,16,4),
                                tensor(128,32,4),tensor(1,32,8),nr,true));
    auto * graph = ggml_new_graph_custom(c, 128, false);
    auto * state = ggml_view_2d(c,op,128*128*32,1,128*128*32*4,128*32*4*4);
    auto * cache = ggml_cpy(c,state,tensor(128*128*32,1,1));
    ggml_build_forward_expand(graph,cache);
    const ggml_tensor * nodes[6] = {op,cache};
    for (int i=0; i<4; ++i) {
        auto * src = op->src[i+1];
        auto * view = ggml_view_4d(c,src,src->ne[0],src->ne[1],4,1,
                                    src->nb[1],src->nb[2],src->nb[3],0);
        auto * cp = ggml_cpy(c,view,tensor(src->ne[0],src->ne[1],4));
        ggml_build_forward_expand(graph,cp);
        nodes[i+2] = cp;
    }
    auto eligible = [&]() {
        return mp_replay_store_check(nullptr,nodes,graph,nullptr,0,GGML_METAL_FUSION_FULL);
    };
    assert(eligible());
    std::swap(nodes[2],nodes[3]);
    assert(!eligible());
    std::swap(nodes[2],nodes[3]);
    ggml_set_op_params_i32(op,2,0);
    assert(!eligible());
    ggml_set_op_params_i32(op,2,1);
    assert(eligible());
    auto * dst = nodes[2]->src[1];
    const_cast<ggml_tensor *>(nodes[2])->data = dst->data = op->src[6]->data;
    assert(!eligible());
    ggml_free(c);
}
"""
