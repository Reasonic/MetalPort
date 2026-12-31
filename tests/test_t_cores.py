"""INT8 products on the processor's matrix unit, against plain sums. Runs only on a Mac that has the unit, and not on the GPU."""
import shutil
import subprocess

import pytest

from validation.gguf import build_t_cores as cores

CXX = shutil.which("clang")
MAIN = """
#include <dispatch/dispatch.h>
#include <stdatomic.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
@CODE@
int main(int count, char ** v) {
    if (!mp_cores_ready()) { puts("none"); return 0; }
    const int K = atoi(v[1]), M = atoi(v[2]), N = atoi(v[3]);
    int8_t * x = malloc((size_t) N*K), * w = malloc((size_t) M*K), * xs, * ws;
    posix_memalign((void **) &xs, 16384, (size_t) N*K); posix_memalign((void **) &ws, 16384, (size_t) M*K);
    __fp16 * y = malloc((size_t) N*M*2);
    uint32_t s = 1;
    double worst = 0;
    for (int turn = 0; turn < 3; ++turn) {      // everything new, then only the tokens, then only the rows
        if (turn != 2) for (size_t i = 0; i < (size_t) N*K; ++i) x[i] = turn ? (int8_t) ((s = s*1664525 + 1013904223) >> 24) : 127;
        if (turn != 1) for (size_t i = 0; i < (size_t) M*K; ++i) w[i] = turn ? (int8_t) ((s = s*1664525 + 1013904223) >> 24) : i/K % 2 ? 127 : -127;
        for (size_t i = 0; i < (size_t) N*M; ++i) y[i] = NAN;
        mp_cores_run(K, M, N, x, w, xs, ws, turn ? turn : 3, y);
        for (int n = 0; n < N; ++n) for (int m = 0; m < M; ++m) {
            int64_t sum = 0;
            for (int k = 0; k < K; ++k) sum += (int) x[(size_t) n*K + k]*w[(size_t) m*K + k];
            const double d = fabs((double) y[(size_t) n*M + m] - (double) (__fp16) ((float) sum/32768));
            if (!(d <= worst)) worst = d;       // NAN counts
        }
    }
    printf("%g", worst);
}
"""


@pytest.fixture(scope="module")
def tool(tmp_path_factory):
    if not CXX:
        pytest.skip("no compiler")
    out = tmp_path_factory.mktemp("cores")
    (out / "main.c").write_text(MAIN.replace("@CODE@", cores.CODE))
    subprocess.run([CXX, "-O2", "-mmacosx-version-min=13.0", out / "main.c", "-o", out / "main"], check=True)      # no option for the unit: the library has none either
    return out / "main"


@pytest.mark.parametrize("shape", [(256, 64, 32), (6656, 64, 64), (19968, 128, 32)])
def test_sums_are_exact(tool, shape):
    out = subprocess.run([tool, *map(str, shape)], check=True, capture_output=True, text=True).stdout.strip()
    if out == "none":
        pytest.skip("no matrix unit")
    assert out == "0"


def test_values_are_filled_in():
    assert cores.fill("@A@ of @B@", A=1, B=2) == "1 of 2"
