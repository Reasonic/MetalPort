"""The limits of the exact long-prompt path for Q4_K."""
import os
import re
import subprocess
from pathlib import Path

import pytest

from validation.gguf import build_t_muse as muse
from validation.gguf import build_t_muse_prompt as long

pytestmark = pytest.mark.skipif("MP_TEST_METAL_SRC" not in os.environ, reason="needs the pinned Metal sources")


@pytest.fixture(scope="module")
def builds():
    raw = {name: (Path(os.environ["MP_TEST_METAL_SRC"])/name).read_text() for name in long.HASHES}
    return muse.patch_sources(dict(raw), "museExact"), long.patch_sources(dict(raw), "museLong")


def holds(text, k, m, n):
    """The value of a C condition over K, M and N."""
    return eval(text.replace("mp_pair_walk_on()", "True").replace("&&", "and"), {}, dict(K=k, M=m, N=n, ne00=k, ne01=m, ne11=n, MP_PAIR_WALK_ON=True))


def test_only_the_prompt_kernel_its_memory_and_the_switch_change(builds):
    before, after = builds
    assert {name for name in before if before[name] != after[name]} == {long.MATMUL, long.HOST, long.OBJC}


def test_host_pairs_and_walk_agree_on_the_shapes(builds):
    """A pair needs 8 KB of threadgroup memory. The host must reserve it for exactly the products that the shader pairs."""
    _, after = builds
    shader = re.search(r"is_same<block_q, block_q4_K>::value &&\s+(MP_PAIR_WALK_ON && K >= [^{]*?)\) \{", after[long.MATMUL])[1]
    host = re.search(r"GGML_TYPE_Q4_K && (mp_pair_walk_on\(\) && ne00 >= [^)]*)\)\)", after[long.HOST])[1]
    outer = "K >= 512 && M >= 128 && N >= 256"               # the older rule for Q5_K stands around the new one
    assert "ne00 >= 512 && ne01 >= 128 && ne11 >= 256" in after[long.HOST]
    assert "&& K >= 1024 && M >= 512 && N >= 512) {" in after[long.MATMUL]
    for k in (256, 768, 1024, 4096, 6656, 19968, 20224):
        for m in (128, 448, 512, 6656, 202048):
            for n in (1, 255, 256, 500, 511, 512, 2048):
                pair = holds(shader, k, m, n)
                assert pair == (holds(host, k, m, n) and holds(outer, k, m, n))
                assert pair == (k <= 19968 and holds("K >= 1024 && M >= 512 && N >= 512", k, m, n))      # the walk


def test_it_fits_the_fast_build_too():
    raw = {name: (Path(os.environ["MP_TEST_METAL_SRC"])/name).read_text() for name in long.HASHES}
    fast = long.pair_walk(muse.repair(muse.release.patch_sources(raw, "fastTileChain")))
    assert long.SHADER in fast[long.MATMUL] and long.HOST_LIMITS in fast[long.HOST]


def test_one_function_switches_the_shader_and_the_host(builds):
    _, after = builds
    assert after[long.OBJC].count("mp_pair_walk_on()") == 1 and after[long.HOST].count("mp_pair_walk_on()") == 1
    # Without the macro both places in the shader are false, so the compiler sees stock's code.
    assert after[long.MATMUL].count("MP_PAIR_WALK_ON &&") == 2


@pytest.mark.parametrize("value, version, expected", [(None, "26.6", 1), (None, "27.0", 0), (None, "15.7", 0), ("0", "26.6", 0), ("1", "15.7", 1), ("", "26.6", 1)])
def test_the_switch_follows_macos_and_the_variable(tmp_path, value, version, expected):
    (tmp_path/"main.c").write_text("""#include <stdbool.h>
#include <stdio.h>
#include <sys/types.h>
""" + long.DECIDE.replace("sysctlbyname(", "fake(").replace("// Long", """static int fake(const char * n, char * to, size_t * size, void * a, size_t b) { (void) n; (void) size; (void) a; (void) b; strcpy(to, VERSION); return 0; }
// Long""") + "int main(void) { printf(\"%d%d\", mp_pair_walk_on(), mp_pair_walk_on()); }")
    subprocess.run(["clang", f'-DVERSION="{version}"', tmp_path/"main.c", "-o", tmp_path/"main"], check=True)
    env = {k: v for k, v in os.environ.items() if k != "MP_PAIR_WALK"} | ({} if value is None else {"MP_PAIR_WALK": value})
    assert subprocess.run([tmp_path/"main"], env=env, text=True, capture_output=True).stdout == f"{expected}{expected}"
