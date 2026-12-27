import os
from pathlib import Path
import subprocess

import pytest

from validation.gguf import build_t_decode_tile as tile
from validation.gguf import build_t_decode_tiletrace as trace
from validation.gguf.build_decode_rows import DEVICE
from validation.gguf.build_exact_stack import patch_sources as exact
from validation.gguf.build_fusion_v5 import TABLE
from validation.gguf.build_prefill import HOST

PICK_TEST = r"""#include <random>
#include <vector>
#include <cstdio>
#include <limits>
#include "draft_gate.h"
#include "t_decode_pick.h"
template<class F> int run(F f){try{return f();}catch(std::runtime_error&){return -9;}}
int main(){std::mt19937 r(3);std::normal_distribution<float>g(0,8);long bad=0,cases=0,thrown=0;
 for(int k=0;k<60000;++k){int n=1+r()%70;if(k%50==0)n=5000+r()%40;std::vector<float>s(n);int kind=r()%7;
  for(auto&x:s){x=kind==1?float(int(r()%4)):g(r);if(kind==2&&r()%2)x=-INFINITY;if(kind==6)x=-INFINITY;}
  if(kind==3)s[r()%n]=NAN;if(kind==4)s[r()%n]=INFINITY;if(kind==5){s[r()%n]=0.f;s[r()%n]=-0.f;}
  float a=0,b=0;int x=run([&]{return mp_choose_draft(s.data(),n,a);}),y=run([&]{return mp_pick(s.data(),n,b);}),z=run([&]{return mp_pick(s.data(),n);});
  ++cases;thrown+=x==-9;if(x!=y||x!=z||(x!=-9&&a!=b))++bad;}
 printf("cases %ld errors expected in %ld, different %ld\n",cases,thrown,bad);return bad!=0;}
"""
ROOT = os.environ.get("MP_TEST_METAL_SRC")
pytestmark = pytest.mark.skipif(not ROOT, reason="needs the pinned Metal sources")


@pytest.fixture(scope="module")
def raw():
    return {k: (Path(ROOT) / k).read_text() for k in tile.HASHES}


def test_control_is_exact_stack(raw):
    assert tile.patch_sources(raw, "exactStack") == exact(raw, "exactStack")


def test_exact_mode_has_no_reordered_sums(raw):
    src = tile.patch_sources(raw, "exactWide")
    assert not any("kernel_mp_check" in s or "kernel_mp_tile_g" in s for s in src.values())


@pytest.mark.parametrize("mode", ["tileDense", "tileWide", "tileGateWide"])
def test_tiles_only_run_on_short_verification(raw, mode):
    src = tile.patch_sources(raw, mode)
    assert src[DEVICE].count("verify_width >= 2 && verify_width <= 8 && verify_width == ne11") >= 1
    assert "kernel_mp_check_%s_%d" in src[DEVICE] and "has_tensor" in tile.SELECT
    for name in ("q5_K", "q6_K", "q8_0"):
        assert f'kernel_mp_check_{name}_4"' in src[tile.TILE]


def test_gate_accepts_two_to_eight_tokens(raw):
    src = tile.patch_sources(raw, "tileGateWide")
    a = src[TABLE].index("static bool mp_verify_gate_check(")
    check = src[TABLE][a:src[TABLE].index("\n}", a)]
    assert "b->ne[1] < 2 || b->ne[1] > 8" in check and "mix->ne[1] != b->ne[1]" in check
    assert not any(f"{k}->ne[1] != 4" in check.replace("x->ne", "") for k in ("b", "mm", "mix"))
    # The tile comes before the four-token kernel, which stays as the fallback.
    assert src[HOST].index("kernel_mp_tile_gate") < src[HOST].index('"kernel_mp_verify_gate"')


def test_trace_builder_follows_parent():
    assert set(trace.MODES) == {m + "Trace" for m in tile.MODES}


def test_vector_pick_equals_plain_scan(tmp_path):
    folder = Path(tile.__file__).parent
    (tmp_path / "t.cpp").write_text(PICK_TEST)
    subprocess.run(["clang++", "-std=c++17", "-O3", f"-I{folder}", tmp_path / "t.cpp", "-o", tmp_path / "t"], check=True)
    out = subprocess.run([tmp_path / "t"], capture_output=True, text=True, check=True).stdout
    assert out.strip().endswith("different 0")
