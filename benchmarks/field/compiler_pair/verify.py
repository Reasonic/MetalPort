"""Offline consistency check for the paired GPU records, using only Python."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "evidence/field/compiler_pair"
DIGEST = "0c28fc075f1879190cb620868f347f26bf6c4aa0982133c6bc8d400a0dbc7336"


def load(name):
    return json.loads((DATA / (name + ".json")).read_bytes())


def digest(value):
    return len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def check(area, lock, regenerate, historical):
    expected = {
        (file, name, i): group
        for file, spec in lock.items()
        if file.endswith(".py") == (area == "U02")
        for name, group in spec["entries"].items()
        for i in range(4)
    }
    main, reserve, rejects = (40, 20, 40) if area == "U02" else (68, 28, 8)
    assert Counter(expected.values()) == {"main": main, "reserve": reserve}
    inputs = {}
    if regenerate:
        import numpy as np
        from panel import inputs as make, fingerprint, sha

        if area == "U01":
            from cuda_panel import vectors as make
        for file, name, step in expected:
            seed = int(sha((file + "_" + name + str(step)).encode())[:8], 16)
            _, args, _ = make(file, name, step, np.random.default_rng(seed))
            inputs[file, name, step] = fingerprint(args)

    def verify(label, build, phase="all", errors=0, archive=None):
        doc = load(label)
        assert doc["torch"] == build
        assert doc["device"] == ("cuda" if build.endswith("+cu128") else "mps")
        if archive:
            assert digest(archive) and doc["archive"] == archive
        else:
            assert doc["area"] == area and doc["phase"] == phase
        wanted = {
            k
            for k, v in expected.items()
            if phase == "all" or v == ("main" if phase == "before" else phase)
        }
        bad = 0
        peak = [0.0, 0.0]
        for row in doc["rows"]:
            k = row["file"], row["name"], row["step"]
            wanted.remove(k)
            assert row["group"] == expected[k]
            assert (
                digest(row["inputs"])
                and inputs.setdefault(k, row["inputs"]) == row["inputs"]
            )
            if "error" in row:
                assert row["error"] and "cpu" not in row and "cuda" not in row
                bad += 1
                continue
            for i, key in enumerate(("cpu", "cuda")):
                x = row[key]
                assert math.isfinite(x) and 0 <= x <= 3e-5, (label, k, key, x)
                peak[i] = max(x, peak[i])
        assert not wanted and bad == errors, (label, wanted, bad)
        n = len(doc["rows"])
        print(f"{label} {n - bad}/{n}  max CPU {peak[0]:.3g}  max CUDA {peak[1]:.3g}")

    verify(area + "-cuda", "2.9.1+cu128")
    if historical:
        verify(area + "-before-2.9.1", "2.9.1", "before", rejects)
    if area == "U02":
        archive = load("native-cuda")["archive"]
        verify("native-cuda", "2.9.1+cu128", archive=archive)
        if historical:
            verify("native-before-2.9.1", "2.9.1", errors=16, archive=archive)
    for build in ("2.9.1", "2.14.0"):
        for phase in ("main", "reserve"):
            verify(f"{area}-{phase}-{build}", build, phase)
        if area == "U02":
            verify("native-" + build, build, archive=archive)
            callers = load("callers-" + build)
            assert callers["torch"] == build
            stats = callers["stats"]
            assert (
                stats["compiler/tuning_trial"] == 56
                and stats["compiler/tuning_hit"] == 4
            )
            assert stats["compiler/triton_blocks_mps"] >= 18
            names = Counter(r["name"] for r in callers["rows"])
            assert len(names) == 6 and set(names.values()) == {3}
            assert all(0 <= r["error"] <= 3e-5 for r in callers["rows"])
            print(f"callers-{build} 18/18")


def check_transfer(regenerate):
    raw = (HERE / "transfer.json").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "75a855e7941ccad3a5f822c60eb8e3dff8dbfdb52c23f651d21d4119d207c6eb"
    )
    expected = {
        (name, i)
        for entry in json.loads(raw).values()
        for name in entry["entries"]
        for i in range(4)
    }
    assert len(expected) == 28
    hashes = {}
    if regenerate:
        from panel import fingerprint
        from transfer import sample

        hashes = {key: fingerprint(sample(*key)[1]) for key in expected}
    for build in ("cuda", "2.9.1", "2.14.0"):
        doc = load("transfer-" + build)
        assert doc["device"] == ("cuda" if build == "cuda" else "mps")
        assert doc["torch"] == ("2.9.1+cu128" if build == "cuda" else build)
        pending = expected.copy()
        for row in doc["rows"]:
            key = row["name"], row["step"]
            pending.remove(key)
            assert (
                digest(row["inputs"])
                and hashes.setdefault(key, row["inputs"]) == row["inputs"]
            )
            assert (
                "error" not in row
                and 0 <= row["cpu"] <= 3e-5
                and 0 <= row["cuda"] <= 3e-5
            )
        assert not pending
        peak = max(r["cuda"] for r in doc["rows"])
        print(f"transfer-{build} 28/28  max CUDA {peak:.3g}")

    # These are a second implementation of the eight existing cases.
    # Compare with the original launchers and never count the inputs twice.
    expected = {
        (name, i)
        for name in json.loads(raw)["swiglu_triton.py"]["entries"]
        for i in range(4)
    }
    assert len(expected) == 8
    archive = load("native-transfer-cuda")["archive"]
    assert digest(archive)
    for build in ("cuda", "2.9.1", "2.14.0"):
        doc = load("native-transfer-" + build)
        assert doc["device"] == ("cuda" if build == "cuda" else "mps")
        assert doc["torch"] == ("2.9.1+cu128" if build == "cuda" else build)
        assert doc["archive"] == archive
        pending = expected.copy()
        for row in doc["rows"]:
            key = row["name"], row["step"]
            pending.remove(key)
            assert hashes[key] == row["inputs"]
            assert row["warps"] == 4 and row["width"] == (8, 32, 64, 256)[key[1]]
            assert "error" not in row and 0 <= row["cpu"] <= 3e-5
            assert 0 <= row["cuda"] <= 3e-5
        assert not pending
        print(
            f"native-transfer-{build} 8/8  max CUDA {max(r['cuda'] for r in doc['rows']):.3g}"
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        action="store_true",
        help="Rebuild input fingerprints with NumPy and PyTorch installed",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="Check a fresh two-build run and local archives without historical baselines",
    )
    raw = (HERE / "lock.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DIGEST
    options = parser.parse_args()
    if options.run_dir:
        import numpy as np

        DATA = options.run_dir
        assert (
            hashlib.sha256((DATA / "llvm.json.gz").read_bytes()).hexdigest()
            == load("native-cuda")["archive"]
        )
        assert (
            hashlib.sha256((DATA / "transfer-llvm.json.gz").read_bytes()).hexdigest()
            == load("native-transfer-cuda")["archive"]
        )
        for area in ("U01", "U02", "transfer"):
            with np.load(DATA / (area + ".npz"), allow_pickle=False) as refs:
                for row in load(area + "-cuda")["rows"]:
                    key = (
                        (row["file"] + "_" if area != "transfer" else "")
                        + row["name"]
                        + str(row["step"])
                    )
                    assert refs[key].item() == row["inputs"]
    for panel in ("U02", "U01"):
        check(panel, json.loads(raw), options.inputs, options.run_dir is None)
    check_transfer(options.inputs)
