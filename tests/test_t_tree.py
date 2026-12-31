"""A check that holds a tree of guesses: which rows see each other. Needs a C++ compiler, no model and no GPU."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from validation.gguf import build_t_muse_halves as halves, build_t_tree as tree

SOURCE = os.environ.get("MP_TEST_METAL_SRC")
CXX = shutil.which("clang++") or shutil.which("g++")
MAIN = """
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <vector>
#define LLAMA_API
template<typename T> T llama_cast(float v) { return v; }
@STATE@
int main() {
    // The text fills cells 0 to 3. Row 0 is the last known token, rows 1 and 2 two guesses for the next one, row 3 follows row 2.
    const int parents[] = {-1, 0, 0, 2};
    mp_tree_rows(parents, 4);
    std::vector<float> mask(4*9, 0.f);
    mp_tree_mask(mask.data(), 9, {4, 8, 5, 7});         // holes of earlier branches are used again, so cells are in no order
    for (int i = 0; i < 4; ++i) { for (int j = 0; j < 9; ++j) std::putchar(std::isinf(mask[i*9 + j]) ? '.' : 'x'); std::putchar(' '); }
}
"""


@pytest.mark.skipif(not CXX, reason="needs a C++ compiler")
def test_a_row_sees_the_text_and_its_ancestors(tmp_path):
    (tmp_path / "main.cpp").write_text(MAIN.replace("@STATE@", tree.STATE))
    subprocess.run([CXX, "-std=c++17", tmp_path / "main.cpp", "-o", tmp_path / "main"], check=True)
    # Cell 6 holds nothing of this batch, so the usual mask decides about it.
    assert subprocess.run([tmp_path / "main"], check=True, capture_output=True, text=True).stdout.split() == ["xxxxx.x..", "xxxxx.x.x", "xxxxxxx..", "xxxxxxxx."]


@pytest.mark.skipif(not SOURCE, reason="needs the pinned sources")
def test_only_the_cache_changes():
    assert not set(tree.sources()) & set(halves.sources())
    text = tree.cache((Path(SOURCE).parents[2] / tree.CACHE).read_text())
    remove = text[text.index("bool llama_kv_cache::seq_rm("):]
    assert text.count("mp_placed[this] = ") == 1 and "mp_dropped" in remove[:remove.index("\n}\n")]
    for name in ("mp_tree_rows", "mp_tree_drop"):
        assert text.count(f'extern "C" LLAMA_API void {name}(') == 1
