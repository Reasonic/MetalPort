"""The longer cache page of build_t_cache_page: where it changes llama.cpp, and that exact mode never gets it."""
import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from validation.gguf import build_t_cache_page as page, build_t_tree as tree

PIN = Path(os.environ["MP_TEST_METAL_SRC"]).parents[2] if os.environ.get("MP_TEST_METAL_SRC") else Path(__file__).parents[1] / ".cache/qwen4-bench/iq4-60/llama.cpp-b13044"


def test_both_files_change_and_the_change_of_the_trees_stays():
    if not PIN.exists():
        pytest.skip("needs llama.cpp's source")
    new = page.joined(tree.sources())
    cache, pools = ((PIN / f).read_text() for f in (page.CACHE, page.POOLS))
    both = new[page.CACHE](cache)
    assert both.count("= mp_cache_page();") == 2 and both.count("n_pad = 256") == both.count("n_pad_cur = 256") == 0
    assert both == page.cache(tree.cache(cache)) != page.cache(cache)
    assert new[page.POOLS](pools).count("mp_cache_page()/4") == 1
    assert page.joined({})[page.CACHE](cache) == page.cache(cache)


def test_only_known_lengths_count(tmp_path):
    if not shutil.which("clang++"):
        pytest.skip("needs a compiler")
    (tmp_path / "a.cpp").write_text("#include <cstdint>\n#include <cstdio>\n#include <cstdlib>\n" + page.CODE + 'int main() { printf("%u", mp_cache_page()); }\n')
    subprocess.run(["clang++", "-std=c++17", tmp_path / "a.cpp", "-o", tmp_path / "a"], check=True)
    keep = {k: v for k, v in os.environ.items() if k != "MP_CACHE_PAGE"}
    for text, want in ((None, 256), ("1024", 1024), ("4096", 4096), ("", 256), ("0", 256), ("-1024", 256), ("1000", 256), ("8192", 256)):
        assert int(subprocess.check_output([tmp_path / "a"], env={**keep, **({} if text is None else {"MP_CACHE_PAGE": text})})) == want


def test_exact_mode_never_gets_it():
    from metalport.gguf import engine
    code = Path(engine.__file__).read_text()
    assert "MP_CACHE_PAGE" in engine.SWITCHES
    assert re.search(r'if mode != "fast":\n\s+env\.pop\("MP_CACHE_PAGE", None\)', code)
