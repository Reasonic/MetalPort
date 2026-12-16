"""Audit the saved compatibility results without Metal, PyTorch or a network."""

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks/compatibility"
DATA = ROOT / "evidence/conformance"
TARGETS = {"U01": (100, 95), "U02": (100, 95), "U03": (50, 45), "U04": (50, 48), "U07": (100, 99)}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(name):
    return json.loads((DATA / name).read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(files):
    return digest(
        "".join(k + files[k] for k in sorted(files) if k.endswith((".py", ".metal"))).encode()
    )


def audit():
    manifest = (BENCH / "lock.json").read_bytes()
    lock = json.loads(manifest)
    scripts = digest("".join(digest(p.read_bytes()) for p in sorted(BENCH.glob("*.py"))).encode())
    checks = read("checks.json")
    old = read("../round123/results.json")["runtime"]
    runtime = {
        p.relative_to(ROOT / "metalport").as_posix(): digest(p.read_bytes())
        for p in (ROOT / "metalport").rglob("*")
        if p.suffix in (".py", ".metal")
    }
    require(checks["runtime"] == runtime, "Use the source revision that generated this evidence")
    require(
        checks["classifier"]["example_sha256"]
        == digest((ROOT / "examples/classify/classify.py").read_bytes()),
        "Photo example changed",
    )
    require(
        checks["classifier"]["device"] == "mps"
        and checks["classifier"]["calls"]["tensor.cuda"] > 0,
        "Photo device",
    )
    require(
        all(v["passed"] == 556 for v in checks["tests"].values()) and len(checks["tests"]) == 2,
        "Unit results",
    )
    for key in ("U02", "U04"):
        require(len({row["repo"] for row in lock[key]}) == len(lock[key]), "Repeated repository")
    require(
        len({x["key"] for x in lock["U01"] + lock["U03"]}) == 150, "Repeated KernelBench submission"
    )
    artifacts = set()
    for variant, expected in [("before", 138), ("after", 400), ("wheel", 400)]:
        obj = read(variant + ".json")
        require(
            obj["lock"] == digest(manifest) and obj["harness"] == scripts,
            "Input or benchmark changed",
        )
        require(
            obj["runtime"] == fingerprint(old if variant == "before" else runtime), "Runtime digest"
        )
        require(
            obj["seed"] == (70231 if variant == "wheel" else 1729)
            and obj["implicit_fallback"] is False,
            "Settings",
        )
        require(set(obj["suites"]) == set(lock) == set(TARGETS), "Suite membership")
        artifacts.add(obj["artifacts"])
        total = 0
        for key, (size, target) in TARGETS.items():
            suite = obj["suites"][key]
            rows = suite["rows"]
            require(
                len(rows) == len(lock[key]) == size and suite["target"] == target,
                key + " denominator or threshold",
            )
            passes = 0
            for i, row in enumerate(rows):
                require(row["index"] == i and type(row["passed"]) is bool, key + " ordering")
                if not row["passed"]:
                    require(row["reason"], key + " missing failure reason")
                    continue
                require(
                    row["calls"] >= (2 if key in ("U01", "U03") else 1), key + " missing launch"
                )
                require(math.isfinite(row["error"]) and row["error"] >= 0, key + " numerical error")
                if key == "U07":
                    limit = {"float32": 0.000005, "float16": 0.001, "bfloat16": 0.008}[
                        lock[key][i]["dtype"]
                    ]
                    require(row["error"] < limit, "Attention error bound")
                passes += 1
            require(
                suite["passes"] == passes and suite["met"] == (passes >= target), key + " score"
            )
            total += passes
        require(total == expected, variant + " result")
        print(variant, total, "/ 400")
    require(len(artifacts) == 1, "Different Triton exports")


if __name__ == "__main__":
    audit()
