"""Verify saved coverage, launch routes and error limits without a GPU."""

import itertools
import json
import sys
from pathlib import Path


def verify(root, version):
    def read(name, route, count):
        data = json.loads((root / f"{name}-{version}.json").read_bytes())
        assert data["torch"] == version
        assert data["implicit_fallback"] is False
        assert data["calls"]["compiler/" + route] == count
        return data

    def check(rows, key, expected, limit):
        assert len(rows) == len(expected)
        assert {key(r) for r in rows} == set(expected)
        for r in rows:
            assert 0 <= r["max_abs"] <= limit

    att = read("attention", "llvm_metal", 8)
    assert (
        att["calls"]["compiler/triton_blocks_mps"] == 14
        and att["calls"]["compiler/shared_spill"] == 6
    )
    assert att["partial_rejected"]
    for mode, limit in (("inline", 1e-5), ("project", 1e-5), ("triton", 0.002)):
        check(
            [r for r in att["rows"] if r["mode"] == mode],
            lambda r: (r["n"], r["d"], r["causal"]),
            [
                (n, d, c)
                for n, d in [(128, 16), (128, 32), (128, 64), (256, 32)]
                for c in ([True, False] if mode == "triton" else [False])
            ],
            limit,
        )
    assert len(att["rows"]) == 16
    rec = read("recurrent", "triton_blocks_mps", 5)
    assert rec["rejected_length"] == 1 and len(rec["rows"]) == 5
    assert {(r["store"], r["branch"]) for r in rec["rows"]} == set(
        itertools.product([True, False], repeat=2)
    )
    assert all(0 <= r["max_abs"] <= 0.0001 for r in rec["rows"])
    blas = read("blas", "sgemm_mps", 48)
    check(
        blas["rows"],
        lambda r: (tuple(r["dims"]), r["ta"], r["tb"], r["beta"]),
        list(
            itertools.product(
                [(1, 7, 5), (17, 13, 9), (31, 33, 64), (67, 35, 19)],
                [False, True],
                [False, True],
                [0.0, -0.375, 1.0],
            )
        ),
        1e-5,
    )
    spec = read("specialize", "llvm_metal", 31)
    assert (
        spec["persistent_hit"]
        and spec["stale_rejections"] == 2
        and spec["caller_checks"] == 6
    )
    assert len(spec["rows"]) == 9 and len({r["source"] for r in spec["rows"]}) == 1
    for i, (h, w, k) in enumerate(
        ((16, 16, "*fp16"), (32, 64, "*fp16"), (16, 16, "*fp32"))
    ):
        rows = spec["rows"][3 * i : 3 * i + 3]
        assert all(r["exact"] and r["kind"] == k and r["shape"] == [h, w] for r in rows)
        assert [r["stride"] for r in rows] == [w, w + 3, w] and all(
            r["hit"] for r in rows[1:]
        )
    shifts = read("shift", "llvm_metal", 4)["rows"]
    assert len(shifts) == 4 and {
        (r["direction"], r["mode"], r["exact"]) for r in shifts
    } == set(itertools.product("lr", ["clamp", "wrap"], [128]))
    math = read("math_ops", "llvm_metal", 7)
    assert math["calls"]["compiler/triton_empty"] == 2
    check(
        math["rows"],
        lambda r: (r["case"], r["n"]),
        [
            ("empty", 0),
            ("edges", 11),
            ("normal", 5001),
            ("wide", 4095),
            ("boundaries", 4097),
        ],
        2e-7,
    )
    print(version, "passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "evidence/field/gaps")
    for version in sys.argv[2:] or ["2.9.1", "2.14.0"]:
        verify(root, version)
