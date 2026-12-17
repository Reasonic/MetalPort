"""Verify the saved M5 measurements and source/wheel comparison offline."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "evidence"


def read(name, folder="round138"):
    return json.loads((ROOT / folder / (name + ".json")).read_text())


def verify():
    sw = read("m5")["software"]
    assert sw == read("validation")["software"] == read("generate")["software"]
    assert read("before")["software"] == read("m5", "round137")["software"]
    assert sw["runtime_sha256"] != read("before")["software"]["runtime_sha256"]
    assert (
        read("m5")["fastwan"]["video_sha256"]
        == read("m5", "round137")["fastwan"]["video_sha256"]
    )
    for mode in ("reserve", "packed"):
        for field in ("logits_sha256", "generated"):
            assert (
                read("generate")[mode][field]
                == read("generate", "round137")[mode][field]
            )
    c = read("compatibility")
    # The compatibility harness hashes text digests of .py and .metal
    # files. The community suite uses binary digests and also includes .cu.
    assert (
        c["runtime"] == read("validation")["compatibility_runtime"]
        and not c["implicit_fallback"]
    )
    for name, count in dict(U01=100, U02=100, U03=50, U04=50, U07=100).items():
        item = c["suites"][name]
        assert len(item["rows"]) == item["passes"] == count and all(
            r["passed"] for r in item["rows"]
        )
    assert (
        c["seed"] == 138033
        and sum(entry["passes"] for entry in c["suites"].values()) == 400
    )
    validation = read("validation")
    assert validation["seed"] == c["seed"] and not validation["implicit_fallback"]
    assert set(validation["checks"]) == {"tests", "wheel-tests"}
    assert all(s.startswith("Ran 690 tests in ") for s in validation["checks"].values())
    runs = read("results")
    import hashlib

    manifest = Path(__file__).with_name("inputs.json").read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == runs["manifest_sha256"]
    assert runs["software"] == sw
    before = read("before")
    assert before["commit"].startswith("9e4eadb")
    assert len(before["failures"]) == 20
    assert before["models"]["gemma3"]["top1"] == 82
    assert (
        before["_swiglu_forward_kernel_tiled"]
        == runs["wheel"]["_swiglu_forward_kernel_tiled"]
    )
    assert "error" in before["models"]["gemma2"]
    previous = runs["wheel"]["round137_dynamic"]
    assert len(previous["extensions"]) == 11
    assert all(
        r["launches"] >= 3 and r["max_error"] < 1e-5
        for r in previous["extensions"].values()
    )
    assert previous["pointcept"]["launches"] == 54
    assert previous["raft"]["partial_tile"] == "rejected"
    digests = set()
    for build in ("source", "wheel"):
        result = runs[build]
        for mode in ("source", "dynamic"):
            row = result[mode]
            assert sum(len(x["rows"]) for x in row.values() if "rows" in x) == 29
            for op, launches in (("channelnorm", 4), ("resample2d", 8)):
                flow = row[op]
                assert (
                    flow["mode"] == mode
                    and flow["counts"]["compiler/llvm_metal"] == launches
                )
                assert len(flow["rows"]) == 2
                for test in flow["rows"]:
                    assert len(test["errors"]) == launches // 2
                    assert max(test["errors"]) <= 1e-5
            classifier = row["classifier"]
            assert classifier["mode"] == mode
            assert classifier["counts"]["compiler/project_extension"] == 1
            assert classifier["params"] == 29918424 and classifier["top5"] == [
                258,
                259,
                261,
                152,
                270,
            ]
            assert (
                classifier["max_error"] < 2e-5
                and classifier["counts"]["compiler/llvm_metal"] == 120
            )
            assert (
                len(classifier["timings_ms"]) == 3 and min(classifier["timings_ms"]) > 0
            )
            digests.add(classifier["logits_sha256"])
            for project in (
                "DAB-DETR",
                "DINO",
                "Deformable-DETR",
                "InternImage",
                "MOTR",
                "Mask2Former",
            ):
                entry = row[project]
                assert entry["mode"] == mode and entry["project"] == project
                assert entry["counts"]["compiler/project_extension"] == 1
                assert entry["counts"]["compiler/llvm_metal"] >= 14
                assert len(entry["layers"]) == {
                    "InternImage": 1,
                    "Deformable-DETR": 5,
                }.get(project, 2)
                assert max(entry["layers"]) < 1e-5
                assert [r["channels"] for r in entry["rows"]] == [4, 8, 32, 7] + (
                    [16] if project == "InternImage" else []
                )
                for r in entry["rows"]:
                    assert len(r["errors"]) == 4
                    assert max(r["errors"]) <= (
                        0.001 if r["dtype"] == "torch.float16" else 1e-5
                    )
        assert (
            result["AdaCoF"]["frame"] < 1e-5
            and result["AdaCoF"]["counts"]["cupy/resident_mixed"] == 4
        )
        for key in (
            "AdaCoF",
            "_geglu_tanh_forward_kernel",
            "_swiglu_forward_kernel_tiled",
        ):
            assert len(result[key]["errors"]) == 2 and max(result[key]["errors"]) < 2e-5
        for name in ("gemma2", "gemma3"):
            model = result["models"][name]
            assert model["top1"] == 82 and model["fused"] == model["calls"] == 6
            assert model["softcaps"] == (6 if name == "gemma2" else 0)
            assert max(model["max_logit_errors"]) < 1e-5
    assert len(digests) == 1
    print(
        "Verified both builds, eight extension integrations, two full vision models, two decoders and 400 compiler cases."
    )


if __name__ == "__main__":
    verify()
