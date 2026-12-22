"""Compare an ONNX source re-export and reviewed plugin source to real engine outputs."""

import hashlib
import json
import sys
import tempfile
from pathlib import Path
import torch
from metalport.runtime import Unsupported, session
from metalport.trt_source import LinearPlugin
from metalport.onnx_graph import ONNXGraph
from project import PLUGIN, CODE, SPEC, MODEL, samples, encode


def refuses(call):
    try:
        call()
    except Unsupported:
        return
    raise AssertionError("Unsupported binding accepted")


@torch.inference_mode()
def main():
    base = Path(sys.argv[1])
    results = {}
    sources = {("metalport", "ShiftSquare", "1"): (CODE, "shift", "square")}
    with tempfile.TemporaryDirectory() as d, session("mps") as counts:
        path = Path(d) / "model.onnx"
        path.write_bytes(MODEL)
        graph = ONNXGraph(path)
        for kind in ("static", "dynamic", "plugin"):
            report = json.loads((base / (kind + ".json")).read_text())
            assert report["fixture"] == SPEC["sha256"]
            assert (
                report["sha256"]
                == hashlib.sha256((base / (kind + ".plan")).read_bytes()).hexdigest()
            )
            assert set(report["bindings"]) == {"features", "scores"}
            assert report["rejected"] == ([1, 9] if kind == "static" else [0, 10])
            gemm = next(x for x in report["layers"] if x["LayerType"] == "gemm")
            assert len(gemm["Inputs"]) == 1 and gemm["Inputs"][0]["Name"] == "features"
            assert "Weights" not in gemm
            if kind == "plugin":
                assert report["plugin"] == PLUGIN
                plugin = LinearPlugin(report["plugin"], sources=sources)
                for change in (
                    dict(name="Unknown"),
                    dict(namespace="a"),
                    dict(source="x"),
                    dict(version="2"),
                    dict(workspace="external"),
                ):
                    refuses(
                        lambda: LinearPlugin(dict(PLUGIN, **change), sources=sources)
                    )
            cases = []
            for a, _ in samples():
                if kind == "static" and len(a) != 4:
                    continue
                data = torch.from_numpy(a).to("mps")
                y = graph(data)
                workspace = []
                if kind == "plugin":
                    refuses(lambda: plugin(y, y))
                    refuses(lambda: plugin(y, torch.empty(y.numel() + 1, device="mps")))
                    scratch = torch.full_like(y, torch.nan)
                    original = y.clone()
                    result = plugin(y, scratch)
                    assert torch.equal(original, y) and torch.equal(scratch, y + 1)
                    workspace = [scratch.nbytes]
                    y = result
                cases.append(
                    dict(n=len(a), output=encode(y.cpu().numpy()), workspace=workspace)
                )
            assert cases == report["cases"]
            results[kind] = dict(matched=[c["n"] for c in cases], plan=report["sha256"])
        assert counts["compiler/llvm_metal"] == 6
        results["calls"] = dict(counts)
    results["torch"] = torch.__version__
    results["direct_plan"] = False
    print(results)
    (base / f"source-{torch.__version__}.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
