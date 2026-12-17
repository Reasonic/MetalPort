"""Bundle the measured records after checking inputs and runtime identity."""

from pathlib import Path
import json
import hashlib
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "outputs/transfer1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((DATA / name).read_bytes())


def main():
    conformance = read("testB.json")
    assert not conformance["implicit_fallback"]
    assert sum(x["passes"] for x in conformance["suites"].values()) == 400
    tests = (DATA / "testB.log").read_text()
    count = re.search(r"Ran (\d+) tests in [^\n]+\n\nOK\n", tests)
    assert count
    runtime = conformance["runtime"]
    pkg = ROOT / "metalport"
    assert (
        runtime
        == hashlib.sha256(
            "".join(
                str(p.relative_to(pkg)) + digest(p)
                for p in sorted(pkg.rglob("*"))
                if p.suffix in (".py", ".metal")
            ).encode()
        ).hexdigest()
    )
    first = read("verify/results-all.json")
    extra = read("verify/results-extra.json")
    native = {**read("requested/results-half.json"), **read("requested/results-extra.json")}
    original = {k: read("before/" + k + ".json") for k in first}
    assert len(set(i["runtime"] for i in original.values())) == 1
    assert all(not i["completed"] and not i["rows"] and i["failure"] for i in original.values())
    assert first.keys() == json.loads((HERE / "lock.json").read_bytes())["models"].keys()
    assert extra.keys() == json.loads((HERE / "extra.json").read_bytes())["models"].keys()
    for group in [first, extra, native, original]:
        for name, info in group.items():
            lock = HERE / ("extra.json" if name in extra else "lock.json")
            assert info["lock"] == digest(lock) and info["name"] == name
            if group is original:
                continue
            assert info["runtime"] == runtime and info["completed"]
            if group is native:
                assert (
                    info["dtype"]
                    == "torch." + json.loads(lock.read_bytes())["models"][name]["config"]["dtype"]
                )
            else:
                assert info["dtype"] == "torch.float32"
                assert all(c["passed"] for row in info["rows"] for c in row["checks"])
    assert native.keys() == {"smollm", "pythia"}
    report = dict(
        device="Apple M5, 32 GB",
        torch=conformance["torch"],
        implicit_fallback=False,
        tests=int(count[1]),
        conformance={k: s["passes"] for k, s in conformance["suites"].items()},
        baseline_commit="3756cce5d51e0c09fbcae6bfefb5807ee23d9f56",
        harness={p.name: digest(p) for p in sorted(HERE.glob("*.py"))},
        before=original,
        after=first,
        extra=extra,
        requested_precision=native,
    )
    out = ROOT / "evidence/transfer"
    out.mkdir(exist_ok=True, parents=True)
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
