"""Recount the fixed input matrices, including the ordered-grid stress runs."""

from pathlib import Path
import json
from .verify_architectures import matrix

ROOT = Path(__file__).resolve().parents[2] / "evidence/field/architectures"
OLDER = (70, 72, 75, 80, 86, 87, 89, 90)
BLACKWELL = (100, 101, 120)
BUILDS = {"291": "2.9.1", "214": "2.14.0"}
PANELS = {
    "cuda126": (OLDER, 128, 18200000),
    "reassembled": (BLACKWELL, 128, 21600000),
    "reassembled-replay": (BLACKWELL, 32, 25370000),
    "ptx87": (BLACKWELL, 192, 22900000),
    "cuda128": (BLACKWELL, 128, 24100000),
    "recheck": (OLDER + BLACKWELL, 32, 26850000),
    "ordered": (OLDER + BLACKWELL, 24, 29530000),
    "wheel-ptx87": (BLACKWELL, 64, 30496000),
}
SEEDS = (24100008, 24100040, 24100044, 24100228)


def audit(root=ROOT):
    if not __debug__:
        raise RuntimeError("Report verification requires assertions")
    audits = {}
    for name, (targets, pairs, seed) in PANELS.items():
        directory = root / name
        files = sorted(directory.glob("*.json.gz"))
        assert {p.name for p in files} == {
            f"{tag}-{a}.json.gz" for tag in BUILDS for a in targets
        }
        result = matrix(files)
        # JSON objects store numeric architecture keys as strings.
        result["inputs"] = {str(k): v for k, v in result["inputs"].items()}
        assert result == json.loads((directory / "audit.json").read_bytes())
        for path, run in zip(files, result["runs"], strict=True):
            tag, arch = path.name.split(".")[0].split("-")
            assert run["arch"] == int(arch)
            assert run["software"]["torch"] == BUILDS[tag]
            assert (run["pairs"], run["seed"]) == (pairs, seed)
            assert run["kernels"] == 400
            assert run["layouts"] == (1 if name.endswith("ptx87") else 2)
        audits[name] = result
    assert audits["ptx87"]["inputs"] == audits["cuda128"]["inputs"]
    assert audits["wheel-ptx87"]["inputs"] == audits["cuda128"]["inputs"]
    assert audits["ordered"]["inputs"] == audits["recheck"]["inputs"]
    assert audits["ordered"]["inputs"] == {
        **audits["cuda126"]["inputs"],
        **audits["reassembled"]["inputs"],
    }
    assert audits["reassembled"]["inputs"] == audits["reassembled-replay"]["inputs"]
    builds = {r["software"]["torch"]: r["software"] for r in audits["cuda128"]["runs"]}
    assert all(
        r["software"] == builds[r["software"]["torch"]]
        for key in ("ordered", "wheel-ptx87")
        for r in audits[key]["runs"]
    )
    stress = root / "guard-stress"
    expected = {
        f"{tag}-{arch}-{seed}.json": (BUILDS[tag], arch, seed)
        for tag in BUILDS
        for arch in BLACKWELL
        for seed in SEEDS
    }
    assert {p.name for p in stress.glob("*.json")} == set(expected)
    packaged = root / "wheel-guards"
    wheel_files = {name for name, (_, _, seed) in expected.items() if seed == 24100040}
    assert {p.name for p in packaged.glob("*.json")} == wheel_files
    for name, (version, arch, seed) in expected.items():
        record = json.loads((stress / name).read_bytes())
        assert record["software"] == builds[version]
        assert record["inputs"] == audits["cuda128"]["inputs"][str(arch)]["primary"]
        assert record["arch"] == arch and record["seed"] == seed
        assert record["panel"] == "primary" and record["layout"] == "cubin"
        assert record["repeat"] == 8192 and record["implicit_fallback"] is False
        (row,) = record["results"]
        assert row["id"] == 30 and row["supplemented"] is False
        assert row["launches"] == row["guards"] == 2 * record["repeat"]
        assert row["max_abs"] == 0
        if name in wheel_files:
            wheel = json.loads((packaged / name).read_bytes())
            assert wheel == dict(
                record,
                layout="native.fatbin",
                repeat=4096,
                results=[dict(row, launches=8192, guards=8192)],
            )
    return {k: v["totals"] for k, v in audits.items()} | {
        "stress": dict(launches=len(expected) * 16384, guards=len(expected) * 16384),
        "wheel-guards": dict(
            launches=len(wheel_files) * 8192, guards=len(wheel_files) * 8192
        ),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
