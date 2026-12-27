"""The repaired draft input ring never leaves its buffer or fills up, and the corrected builds differ from their parents in that alone."""
import difflib
import os
import subprocess
from pathlib import Path

import pytest

from validation.gguf import build_t_cycle_chain as chain, build_t_decode_fixed as first, build_t_decode_fixed2 as fixed

ROOT = os.environ.get("MP_TEST_METAL_SRC")

RING = """
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define MP_CHAIN_STAGE (1u << 18)
#define GGML_ABORT(x) do { printf("full"); exit(0); } while (0)
#define memcpy(to, from, n) (void) (to)
static struct { struct { char * contents; } stage; size_t head, since; int n_copies; bool ready, hold; } mp_chain;
static void mp_chain_drain(void) { mp_chain.head = mp_chain.since = 0; }
@CODE@
// One cycle is a group of graphs with 12 inputs each. "waits": the worker reads the drafts after every cycle, which resets the count.
int main(int argc, char ** argv) {
    static char bytes[MP_CHAIN_STAGE];
    const bool waits = argc > 1;
    unsigned long outside = 0, overlaps = 0;
    size_t last_end = 0;
    srand(7);
    mp_chain.ready = true;
    for (int cycle = 0; cycle < 200000; ++cycle) {
        mp_chain_hold(true);
        for (int i = 0; i < 12; ++i) {
            const size_t size = 1 + (size_t) rand() % (i % 3 ? 256 : 4096), at = mp_chain_keep(bytes, size);
            ++mp_chain.n_copies;
            outside += at + size > MP_CHAIN_STAGE;
            overlaps += at != 0 && at != last_end;   // either the next free place or the start
            last_end = at + ((size + 255) & ~(size_t) 255);
        }
        mp_chain.n_copies = 0;   // the graph took them
        mp_chain_hold(false);
        if (waits) mp_chain.since = 0;
    }
    printf("%lu %lu", outside, overlaps);
}
"""


def run(tmp_path, text, *args):
    code = text[text.index("static size_t mp_chain_keep("):text.index("static void mp_chain_queue(")]
    a = text.index("static void mp_chain_hold(bool on)")
    code += text[a:text.index("static void mp_chain_grab(", a)]
    (tmp_path / "ring.c").write_text(RING.replace("@CODE@", code))
    subprocess.run(["cc", "-O1", "-w", "-o", tmp_path / "ring", tmp_path / "ring.c"], check=True)
    return subprocess.run([tmp_path / "ring", *args], check=True, capture_output=True, text=True).stdout


def test_ring_is_never_left(tmp_path):
    old = chain.CODE.read_text()
    assert int(run(tmp_path, old, "waits").split()[0]) > 0
    assert run(tmp_path, fixed.repair(old), "waits") == "0 0"


def test_ring_never_fills_without_a_chain_of_drafts(tmp_path):
    old = chain.CODE.read_text()
    assert run(tmp_path, first.repair(old)) == "full"
    assert run(tmp_path, fixed.repair(old)) == "0 0"


@pytest.mark.skipif(not ROOT, reason="set MP_TEST_METAL_SRC to the pinned ggml-metal sources")
@pytest.mark.parametrize("mode", fixed.MODES)
def test_only_the_ring_changes(mode):
    raw = {f: (Path(ROOT) / f).read_text() for f in fixed.HASHES}
    parent = fixed.PARENTS[mode]
    old = {**raw, **parent.patch_sources({f: raw[f] for f in parent.HASHES}, mode)}
    new = fixed.patch_sources(raw, mode)
    assert [f for f in new if new[f] != old[f]] == [fixed.CONTEXT]
    changed = [x for x in difflib.ndiff(old[fixed.CONTEXT].splitlines(), new[fixed.CONTEXT].splitlines()) if x[0] in "+-"]
    assert len(changed) == 9 and all("wrap" in x or "skip" in x or "mp_chain" in x or x[2:] in ("}", "    // No copy is pending between graphs, so waiting is safe here.") for x in changed)
