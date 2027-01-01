"""Freeze A: the parents plus prompt's guard, and a worker that uses the large prompt pieces for Qwen4 only."""
import os
from pathlib import Path

import pytest

from validation.gguf import build_t_decode_fixed2 as fixed, build_t_decode_release as release, build_t_expert_chain as chain

ROOT = os.environ.get("MP_TEST_METAL_SRC")


@pytest.mark.skipif(not ROOT, reason="set MP_TEST_METAL_SRC to the pinned ggml-metal sources")
@pytest.mark.parametrize("mode", release.MODES)
def test_library_is_the_repaired_one_with_the_guard(mode):
    raw = {f: (Path(ROOT) / f).read_text() for f in release.HASHES}
    old, new = fixed.patch_sources(raw, mode), release.patch_sources(raw, mode)
    assert [f for f in new if new[f] != old[f]] == [release.COMMON]
    assert "known.yes()" in new[release.COMMON]


def test_worker_differs_in_the_architecture_condition_only():
    (old, header), (new, same) = chain.sources("chainsafe"), release.worker_sources()
    # One pass over the last batch hands the rows on where they are: in the GPU buffer, if there is one.
    both = "        if (rows) replay_rows(ids,pos,n);\n        else replay(ids,pos,n);\n"
    assert same.count(both) == 1 and header == same.replace(both, "        replay(ids,pos,n);\n")
    old, new = old.splitlines(), new.splitlines()
    assert len([x for x in new if x not in old]) == 4 and len([x for x in old if x not in new]) == 3
    assert '        cp.n_ubatch = arch == "qwen4exp" ? 4096 : 2048;' in new
