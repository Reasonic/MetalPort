import os
import re
from pathlib import Path

import pytest

from validation.gguf import build_exact_stack as base
from validation.gguf import build_t_prompt_blocks as blocks
from validation.gguf import build_t_prompt_chain as chain
from validation.gguf import build_t_prompt_dead as dead
from validation.gguf import build_t_prompt_exact as exact
from validation.gguf import build_t_prompt_best as best
from validation.gguf import build_t_prompt_few as few
from validation.gguf import build_t_prompt_late as late
from validation.gguf import build_t_prompt_more as more
from validation.gguf import build_t_prompt_proof as proof
from validation.gguf import build_t_prompt_short as short
from validation.gguf import build_t_prompt_stage as stage
from validation.gguf import build_t_prompt_streams as streams

SOURCE = os.environ.get("MP_TEST_METAL_SRC")
BUILDERS = (exact, late, stage, short, blocks, streams, more, best, proof, chain, dead, few)


def raw(build):
    return {f: (Path(SOURCE) / f).read_text() for f in build.HASHES}


def test_modes_do_not_collide_and_reject_unknown_names():
    names = [m for b in BUILDERS for m in b.MODES]
    assert len(names) == len(set(names)) and not set(names) & set(base.MODES)
    for build in BUILDERS:
        with pytest.raises(ValueError):
            build.patch_sources({}, "exactStack")


@pytest.mark.skipif(not SOURCE, reason="needs the b13044 Metal sources")
@pytest.mark.parametrize("build,mode", [(b, m) for b in BUILDERS for m in b.MODES])
def test_every_mode_only_adds_to_exact_stack_kernels(build, mode):
    text = raw(build)
    before = {**text, **base.patch_sources({f: text[f] for f in base.HASHES}, "exactStackAudit" if mode.endswith("Audit") else "exactStack")}
    after = {**text, **build.patch_sources(dict(text), mode)}
    for name in after:
        if name.endswith(".metal"):
            assert after[name].startswith(before[name]), name
        assert not re.search(r"@[A-Z0-9]+@", after[name].replace(before[name], "")), name
    assert after != before


@pytest.mark.skipif(not SOURCE, reason="needs the b13044 Metal sources")
def test_gate_product_is_kept_out_of_fast_math():
    # Under fast math x*(1/(1 + exp)) became one division and changed the scores.
    text = late.patch_sources(raw(late), "lateGate")["kernels/norm.metal"]
    assert re.search(r"\{\n#pragma METAL fp math_mode\(safe\)\n\s+out\[pos\] = weighted\*activation;", text)


@pytest.mark.skipif(not SOURCE, reason="needs the b13044 Metal sources")
def test_optional_kernels_never_reach_the_exact_modes():
    for build in (exact, late, stage, short, more):
        for mode in [m for m in build.MODES if not m.startswith("moreBest")]:
            text = "".join(build.patch_sources(raw(build), mode).values())
            assert "kernel_mp_delta_apply" not in text and "kernel_mp_index_scores" not in text


def solve_block(decay, beta, keys, queries, state, values):
    """The block form used by blockDelta, in plain Python, for one state row."""
    n = len(keys)
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    full = [1.0]
    for d in decay:
        full.append(full[-1] * d)
    look = [dot(state, k) * full[t + 1] for t, k in enumerate(keys)]
    gain = []
    for t in range(n):
        seen = look[t] + sum(gain[u] * full[t + 1] / full[u + 1] * dot(keys[u], keys[t]) for u in range(t))
        gain.append((values[t] - seen) * beta[t])
    out = [dot(state, q) * full[t + 1] + sum(gain[u] * full[t + 1] / full[u + 1] * dot(keys[u], q) for u in range(t + 1))
           for t, q in enumerate(queries)]
    end = [s * full[n] + sum(gain[u] * full[n] / full[u + 1] * keys[u][i] for u in range(n)) for i, s in enumerate(state)]
    return out, end


def test_block_form_equals_the_token_loop():
    import random

    rng = random.Random(3)
    vec = lambda n: [rng.gauss(0, 1) for _ in range(n)]
    n, width = 16, 8
    decay, beta = [rng.uniform(0.9, 1) for _ in range(n)], [rng.random() * 0.2 for _ in range(n)]
    keys, queries, state, values = [vec(width) for _ in range(n)], [vec(width) for _ in range(n)], vec(width), vec(n)
    s, want = list(state), []
    for t in range(n):
        s = [x * decay[t] for x in s]
        d = (values[t] - sum(x * k for x, k in zip(s, keys[t]))) * beta[t]
        s = [x + d * k for x, k in zip(s, keys[t])]
        want.append(sum(x * q for x, q in zip(s, queries[t])))
    out, end = solve_block(decay, beta, keys, queries, state, values)
    assert out == pytest.approx(want, abs=1e-9) and end == pytest.approx(s, abs=1e-9)
