"""CPU checks for confidence-gated drafting and its offline replay."""
from pathlib import Path
import subprocess

import pytest

from validation.gguf import build_draft_gate, draft_policy

ROOT = Path(__file__).parents[1]


def row(pos, chain, chance, width=4, changed=False, ms=17.0):
    return dict(pos=pos, chain=chain, chance=chance, width=width, changed=changed,
                target_ms=ms, draft_ms=[1.0] * len(chance))


def test_native_gate_matches_greedy_scan(tmp_path):
    source = tmp_path / "gate.cpp"
    source.write_text(r'''
#include <cmath>
#include <vector>
#include <random>
#include <stdexcept>
#include <cassert>
#include "draft_gate.h"
int main() {
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0, 4);
    for (int trial=0; trial<200; ++trial) {
        std::vector<float> x(4096);
        for (auto & v:x) v=std::round(normal(rng)*8)/8;  // force ties
        for (int i=3000;i<4096;++i) x[i]=-INFINITY;
        int best=-1; float top=-INFINITY; double sum=0;
        for (int i=0;i<4096;++i) if (x[i]>top) { top=x[i]; best=i; }
        for (float v:x) sum+=std::exp(double(v)-top);
        float p=0;
        assert(mp_choose_draft(x.data(),4096,p)==best);
        assert(std::fabs(p-1/sum)<1e-5);
    }
    for (float bad:{NAN,INFINITY,-INFINITY}) {
        std::vector<float> x(8,bad);
        bool threw=false; float p;
        try { mp_choose_draft(x.data(),8,p); } catch (const std::runtime_error &) { threw=true; }
        assert(threw);
    }
    DraftGate g;
    g.floor=.5f; g.begin();
    assert(g.admit(1,.9f,0) && g.admit(2,.6f,0) && !g.admit(3,.9f,0));
    g.begin(); assert(g.admit(1,.5f,0) && g.tokens.size()==1);
    g.floor=0; g.begin();
    for (int i=0;i<7;++i) assert(g.admit(i,1e-30f,0));
}
''')
    exe = tmp_path / "gate"
    subprocess.run(["clang++", "-O2", "-std=c++17", f"-I{ROOT / 'validation/gguf'}", source, "-o", exe], check=True)
    subprocess.run([exe], check=True)


def test_sources_leave_target_selection_alone():
    from metalport.gguf import engine
    original = (Path(engine.__file__).parent / "engine.cpp").read_text()
    choose = original[original.index("    int choose("):original.index("// An optional model plugin")]
    for mode in build_draft_gate.MODES:
        cpp, header = build_draft_gate.sources(mode)
        assert choose in cpp and "gate.admit" in header
    assert "trace.push_back" not in build_draft_gate.sources("draftgate")[0]
    with pytest.raises(ValueError):
        build_draft_gate.sources("other")


def test_replay_counts_and_stops():
    ids = [9, 1, 2, 3, 4, 5]
    trace = [row(100, [1, 2, 7], [.9, .8, .2]), row(101, [2, 3, 4], [.9] * 3),
             row(102, [3, 4, 5], [.9] * 3), row(103, [4, 5, 0], [.9] * 3), row(104, [0], [.1])]
    base = draft_policy.replay(ids, trace, draft_policy.fixed(3))
    # The first cycle rejects its third guess, then two outputs remain.
    assert (base["cycles"], base["draft_n"], base["accepted_n"], base["rejections"]) == (2, 4, 3, 1)
    assert base["accepted_n"] + base["cycles"] == len(ids) - 1
    gate = draft_policy.replay(ids, trace, draft_policy.gated(.5, 3))
    assert (gate["cycles"], gate["draft_n"], gate["rejections"]) == (2, 3, 0)


def test_width_snapping():
    policy = draft_policy.gated(.5, 7, (1, 4))
    assert policy([.9, .9, .1], 9) == (3, 0)
    assert policy([.99] * 7, 9) == (7, 3)
    assert draft_policy.gated(0, 3)([.01] * 7, 9) == (3, 3)
