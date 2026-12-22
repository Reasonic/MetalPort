"""Offline audit of the paired reports. Requires no CUDA or Apple libraries."""

import base64
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
D = HERE.parents[2] / "evidence/field/rtx"


def read(name):
    return json.loads((D / (name + ".json")).read_bytes())


def traces():
    hashes = read("../u117/ordered")["replay_sha256"]
    assert (
        hashes == read("../u117/ordered-rtx4070")["replay_sha256"] and len(hashes) == 48
    )
    for report in ["timeline", "second", "timeline-610"]:
        a = read(report)
        assert a["streams"] == [0, 1, 2, 0, 1] and a["escaped_views_preserved"]
        assert [r["sha256"] for r in a["replays"]] == hashes
        for r in a["replays"]:
            t = r["offset_us"]
            assert len(t) == 5 and t == sorted(t) and t[-1] > 0 and t[0] == 0
        assert [r["allocated"] for r in a["pool"] if r["phase"] == "reset"] == [
            512,
            1024,
        ]
        assert a["pool"][-1]["reserved"] == 0
    assert read("negative")["first_phase"] == 24
    mac = read("mps")
    assert mac["stage_bytes_and_reuses"] == [[128, 0], [128, 1], [128, 2]]
    assert mac["last_reset_freed_pool"] and mac["output_preserved"]


def programs():
    cuda = read("cuda-kernels")
    assert len(cuda["lanes"]) == 28 and cuda["permute"]["n"] == 65536
    assert (
        hashlib.sha256((HERE / "permute.py").read_bytes()).hexdigest()
        == cuda["permute"]["source"]
    )
    for name in ["cuda-kernels", "kernels-2.9.1", "kernels-2.14.0"]:
        r = read(name)
        assert r["lanes"] == cuda["lanes"] and r["permute"] == cuda["permute"]
        for signed in ("atomic", "unsigned"):
            assert [v["n"] for v in r[signed]] == [
                n for n in (1, 7, 32, 63, 128) for _ in range(4)
            ]
            for v in r[signed]:
                assert len(v["winners"]) == 13 and all(
                    0 <= i < v["n"] for i in v["winners"]
                )
        assert cuda["math"]["inputs"] == r["math"]["inputs"]
        for key, limit in [("abs_bits", 0), ("exp_bits", 2)]:
            assert len(r["math"][key]) == 548
            for i, j in zip(cuda["math"][key], r["math"][key], strict=True):
                if (i & 0x7FFFFFFF) > 0x7F800000:
                    assert (j & 0x7FFFFFFF) > 0x7F800000
                else:
                    assert abs(i - j) <= limit
    for kind, n, limit in [("attn", 12, 0.001), ("sort", 96, 0.00015)]:
        base = read(kind + "-cuda")
        for build in ("mps", "214"):
            m = read(kind + "-" + build)
            assert m["source"] == base["source"] and len(m["rows"]) == n
            for a, b in zip(base["rows"], m["rows"], strict=True):
                assert a["shape"] == b["shape"] and 0 <= b["vs_cuda"] <= limit
    baseline = read("sine-cuda")
    assert sum(r["n"] for r in baseline["rows"]) == 13204
    for build in ("2.9.1", "2.14.0"):
        report = read("sine-" + build)
        assert report["source"] == baseline["source"]
        for r, b in zip(report["rows"], baseline["rows"], strict=True):
            assert all(r[k] == b[k] for k in ("inputs", "n", "name"))
            assert (
                r["different"] == 0
                and r["cuda"] == 0
                and max(r["cpu"], b["cpu"]) <= 2e-7
            )
    original = read("nvidia")
    assert [(r["id"], r["compiled"]) for r in original["cases"]] == [
        (5, False),
        (104, True),
    ]
    assert original["devices"] == 1 and len(original["single_rank_only"]) == 4
    assert [r["id"] for r in read("upstream") if r["same_as_pinned"]] == [5, 104]


def images():
    reports = json.loads(gzip.decompress((D / "corpus.json.gz").read_bytes()))
    paired = json.loads(gzip.decompress((D / "paired.json.gz").read_bytes()))
    deltas = {
        f: h
        for h, f in (
            line.split() for line in (D / "deltas.sha256").read_text().splitlines()
        )
    }
    assert len(paired) == len(deltas) == 15
    direct = []
    reference = reports["field-89-cubin"]
    keys = [x[0] for x in reference["rows"]]
    assert len(keys) == 806 and len(set(keys)) == 400 and len(reports) == 17
    sums = {
        filename: hashcode
        for hashcode, filename in (
            line.split() for line in (D / "driver610.sha256").read_text().splitlines()
        )
    }
    assert len(sums) == 17
    for f, local in [("clean.json", "cuda-images.json"), ("nccl.json", "nvidia.json")]:
        assert hashlib.sha256((D / local).read_bytes()).hexdigest() == sums[f]
    passed = exact = buffers = 0
    for arch in (70, 72, 75, 80, 86, 87, 89):
        for layout in ["ptx"] if arch < 80 else ["ptx", "cubin", "native.fatbin"]:
            name = f"field-{arch}-{layout}"
            a = reports[name]
            m = paired[f"metal-{arch}-{layout}"]
            assert m["counts"]["compiler/llvm_metal"] == 806
            assert m["delta"] == deltas[f"delta-{arch}-{layout}.npz"]
            assert all(
                a[k] == m[k] for k in ("manifest", "inputs", "data", "layout", "arch")
            )
            assert [r[0] for r in m["rows"]] == keys
            direct.extend(r[2] for r in m["rows"])
            assert (a["arch"], a["layout"]) == (arch, layout)
            assert a["inputs"] == reference["inputs"] and a["data"] == reference["data"]
            assert (
                a["manifest"]
                == (reports["field-70-ptx"] if arch < 80 else reference)["manifest"]
            )
            raw = (json.dumps(a, separators=(",", ":")) + "\n").encode()
            assert hashlib.sha256(raw).hexdigest() == sums[name + ".json"]
            if arch == 87 and layout != "ptx":
                old = reports[f"rejected-87-{layout}"]
                assert old["rows"] == [[k, 209] for k in sorted(set(keys))]
                assert all(
                    old[k] == a[k]
                    for k in ("arch", "layout", "manifest", "inputs", "data")
                )
            assert [x[0] for x in a["rows"]] == keys
            for _, cpu, mps, n in a["rows"]:
                assert math.isfinite(cpu) and 0 <= mps <= 2e-6 and n > 0
                passed += 1
                exact += int(mps == 0)
                buffers += n
    assert (passed, exact, buffers) == (12090, 11550, 32310)
    assert len(direct) == 12090 and direct.count(0) == 11459
    assert all(0 <= err <= 2e-6 for err in direct)
    print(
        "Matched layouts",
        len(direct),
        "numerically equal",
        direct.count(0),
        "max abs",
        max(direct),
    )
    rows = read("cuda-images")["rows"]
    assert rows == read("mps-images")["rows"] and len(rows) == 124
    assert len({row[2] for row in rows}) == 20
    for ext in ("", "-cubin", "-fatbin"):
        a, b = [read(dev + "-fault" + ext) for dev in ("cuda", "mps")]
        assert (
            a["image"] == b["image"]
            and a["status"] == 719
            and b["error"] == "Unsupported"
        )
    for dev in ("cuda", "mps"):
        a = read(dev + "-interop")
        assert a["owner_after_release"] and a["unchanged_after_error"]
        assert [a["errors"][k][1] for k in ("symbol", "block")] == (
            [500, 1] if dev == "cuda" else [None, None]
        )
    assert read("mps-interop")["rejected_foreign"]


def engines():
    fixture = read("../local30/engine")
    by_size = {
        r["outputs"]["scores"]["shape"][0]: r["outputs"]["scores"]["bytes"]
        for r in fixture["cases"]
    }
    for kind in ("static", "dynamic", "plugin"):
        a = read(kind)
        assert a["fixture"] == fixture["sha256"] and a["rejected"] == (
            [1, 9] if kind == "static" else [0, 10]
        )
        sizes = [4] if kind == "static" else [1, 4, 9]
        assert [r["n"] for r in a["cases"]] == sizes
        for r in a["cases"]:
            n = r["n"]
            expected = base64.b64decode(by_size[n])
            if kind == "plugin":
                fmt = f"<{2 * n}f"
                expected = struct.pack(
                    fmt, *[(x + 1) ** 2 for x in struct.unpack(fmt, expected)]
                )
            assert expected == base64.b64decode(r["output"]["bytes"])
            assert r["workspace"] == ([8 * n] if kind == "plugin" else [])
        for build in ("2.9.1", "2.14.0"):
            m = read("source-" + build)
            assert m[kind] == dict(matched=sizes, plan=a["sha256"])
            assert not m["direct_plan"] and m["calls"]["compiler/llvm_metal"] == 6


def workers():
    ex = read("exchange")
    assert ex["preflight_rejections"] == 5 and ex["host_staged"]
    assert [r[0] for r in ex["rows"]] == [
        "broadcast",
        "all_reduce",
        "all_gather",
        "reduce_scatter",
        "send_recv",
    ] * 40
    a = read("shards")
    for s in (a, read("shards-repeat")):
        assert s["control"] == a["control"] and s["manifest"] == a["manifest"]
        assert [r["device"] for r in s["workers"]] == ["mps", "cuda"]
        assert [r["weights_bytes"] for r in s["workers"]] == [5760, 5760]
        assert [r["phase"] for r in s["losses"] if 0 < r["detected_s"] < 20] == [
            "load",
            "collect",
            "decode",
        ]
        assert len(s["recoveries"]) == 12 and len(s["paired"]) == len(s["single"]) == 5
        for r in s["recoveries"] + s["paired"] + s["single"]:
            assert (
                r["score_vectors"] == r["cache_matches"] == 18 and r["max_error"] < 1e-6
            )
            if r.get("mode", "experts") == "experts":
                assert r["tokens"] == a["single"][0]["tokens"] and set(r["owners"]) == {
                    0,
                    1,
                }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    for check in (programs, images, engines, workers, traces):
        check()
        print(check.__name__, "OK")
