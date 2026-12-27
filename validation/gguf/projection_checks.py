"""Verify hardware dispatch, scratch sizes and fallback coverage independently of output hashes."""

from collections import Counter
from .build_projection_stream import LAYOUTS

SLENDER = {
    "m128": (4096, 128, 2048),
    "m192": (5120, 192, 4096),
    "m256": (8192, 256, 2048),
    "m260": (8192, 260, 2048),
    "m320": (6144, 320, 3072),
    "m384": (3072, 384, 4096),
    "m512": (4096, 512, 4096),
    "m640": (4096, 640, 2048),
    "odd": (4608, 300, 2051),
    "tail": (8192, 260, 2044),
    "short": (8192, 260, 1024),
}


PANELS = {
    "hold1": (3584, 256, 3072),
    "hold2": (7168, 448, 2048),
    "hold3": (5120, 324, 4096),
    "hold4": (4096, 192, 8192),
    "hold5": (6144, 256, 2560),
    "hold6": (10240, 384, 2048),
    "target": (8192, 260, 2048),
    "long": (6144, 384, 4096),
}
Q8 = ((4096, 2048, 2048), (8192, 260, 2048), (2048, 8192, 2048))
BROAD = (
    *Q8,
    (2048, 512, 2048),
    (1536, 388, 1031),
    (6144, 384, 4096),
    (512, 2048, 2048),
)
STAGED = (*Q8, (2048, 12288, 2048), (1280, 5632, 1024), (1024, 1032, 519))


def check_projection_dispatch(suite, mode, log):
    actual = Counter(
        line
        for line in log.splitlines()
        if line.startswith(("MP_STAGE ", "MP_STREAM8 "))
    )
    expected = Counter()
    name = mode.removeprefix("repeat_")
    if name in LAYOUTS:
        cases = {
            "panels": PANELS.values(),
            "slender": SLENDER.values(),
            "stream8": BROAD,
            "reuse8": Q8,
        }[suite]
        rows, _, depth, copies = LAYOUTS[name]
        for k, m, n in cases:
            expected[f"MP_STREAM8 {k} {m} {n} {2 * rows * depth * copies}"] = (
                81 if suite == "panels" else 13
            )
    elif name != "control":
        for k, m, n in STAGED:
            size = k * m // 32 * 40 if name.startswith("codes") else 2 * k * m
            expected[f"MP_STAGE {k} {m} {n} {size}"] = 13
    if actual != expected:
        raise ValueError(
            f"Incomplete projection dispatch, missing {expected - actual}, extra {actual - expected}"
        )
