"""Command buffers of a Qwen4 graph end behind the sum of a half layer. The function itself, in plain C."""
import shutil
import subprocess

import pytest

from validation.gguf import build_t_block_ends as ends

PROGRAM = """#include <stdio.h>
#include <string.h>
#define MIN(a, b) ((a) < (b) ? (a) : (b))
struct ggml_tensor { char name[64]; };
struct ggml_cgraph { int n_nodes; struct ggml_tensor ** nodes; };
static int ggml_metal_fusion_max(struct ggml_cgraph * gf, int i) { (void) gf; return i % 3 == 0 ? 2 : 1; }
@CODE@int main(int c, char ** v) {
    static struct ggml_tensor t[400]; static struct ggml_tensor * n[400];
    for (int i = 0; i < 400; ++i) { n[i] = t + i; snprintf(t[i].name, 64, i % 84 == 83 && c > 1 ? "hc_combine-%d" : "node_%d", i); }
    struct ggml_cgraph g = {400, n};
    for (int i = 1; i <= 400; ++i) printf("%d ", mp_block_end(&g, i));
}
"""


def test_ends(tmp_path):
    if not shutil.which("clang"):
        pytest.skip("needs a C compiler")
    (tmp_path / "t.c").write_text(PROGRAM.replace("@CODE@", ends.CODE))
    subprocess.run(["clang", "-o", tmp_path / "t", tmp_path / "t.c"], check=True)
    run = lambda *a: [int(x) for x in subprocess.run([tmp_path / "t", *a], check=True, capture_output=True, text=True).stdout.split()]
    assert run() == list(range(1, 401))                          # other models: as before
    for cut, end in enumerate(run("qwen4"), 1):
        goal = (cut + 83)//84*84                                 # behind the next sum
        assert goal <= end <= goal + 1 if goal <= 336 else end == cut, (cut, end)


def test_only_later_blocks():
    out = ends.apply({ends.CONTEXT: ends.COMPUTE + ends.CUT})[ends.CONTEXT]
    assert out.index("static int mp_block_end") < out.index(ends.COMPUTE) < out.index("if (i0 > 0) i1 = mp_block_end(gf, i1);") < out.index(ends.CUT)
