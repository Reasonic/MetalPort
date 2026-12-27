import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from validation.gguf import build_pair_filter as trial


class PairFilter(unittest.TestCase):
    def test_possible_prefix(self):
        code = """
#include <vector>
#include <cassert>
enum ggml_op { A, B, C, D, GGML_OP_COUNT };
struct pattern { std::vector<ggml_op> ops; };
static const std::vector<pattern> ggml_metal_fusions = {
    {{A,B}}, {{A,B,C}}, {{D}}, {{}}, {{C,A,D}}, {{A,C}}
};
""" + trial.FILTER + """
int main() {
    for (int i=0; i<GGML_OP_COUNT; ++i) for (int j=0; j<GGML_OP_COUNT; ++j) {
        bool ok=false;
        for (const auto & p : ggml_metal_fusions)
            if (p.ops.size()>1 && p.ops[0]==i && p.ops[1]==j) ok=true;
        assert(mp_possible_pair(ggml_op(i), ggml_op(j)) == ok);
    }
    assert(mp_possible_pair(GGML_OP_COUNT,A));
}
"""
        with tempfile.TemporaryDirectory() as temp:
            exe = str(Path(temp)/"pairs")
            subprocess.run(["clang++", "-std=c++17", "-x", "c++", "-", "-o", exe],
                           input=code.encode(), check=True)
            subprocess.run([exe], check=True)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned(self):
        raw = {}
        for name, expected in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        src = trial.patch_sources(raw, "pairFilter")
        for block in (trial.FILTER, trial.EARLY, trial.PREFIX):
            self.assertEqual(src[trial.TABLE].count(block), 1)
            src[trial.TABLE] = src[trial.TABLE].replace(block, "")
        self.assertEqual(src, trial.build_proof.patch_sources(raw, "control"))
