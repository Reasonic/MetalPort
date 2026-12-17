"""One isolated adapter experiment using the transfer fixtures."""

import hashlib
import importlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
from contextlib import ExitStack

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/transfer"))
import run as fixture  # noqa: E402

OUT = ROOT / "outputs/v022/compare"
PINS = {
    "mpsify": "3514a37cbecaf533e663fd4926306c1afc80ebc5",
    "TorchDevice": "8314b79d78822817e3db2931bdd035d1526296cc",
}


def adapter(mode):
    pkg = ROOT / ".cache/compare" / mode
    sys.path.insert(0, str(pkg))
    lib = importlib.import_module(mode)
    assert Path(lib.__file__).resolve().is_relative_to(pkg)


def support(name, mode):
    fixture.verify(name)
    case = fixture.PLAN["models"][name]
    base = fixture.CACHE / "project" / name
    os.chdir(base)
    sys.path.insert(0, str(base))
    torch.manual_seed(fixture.PLAN["seed"])
    inputs = [fixture.batch(name, n, fixture.PLAN["seed"]) for n in case["inputs"]]
    row = {"name": name, "mode": mode, "revision": PINS[mode], "completed": False}
    stage = "adapter"
    try:
        adapter(mode)
        stage = "load"
        model = fixture.build(name, case["config"]).eval().cuda()
        assert all(t.is_mps for t in model.parameters())
        if name == "ladder":
            with torch.device("cuda"):
                model.setup_caches(1, 64)
        stage = "forward"
        for host in inputs:
            result = fixture.invoke(name, model, tuple(t.cuda() for t in host))
            assert all(t.is_mps and t.numel() and t.isfinite().all().item() for t in result)
        row["completed"] = True
    except Exception as err:
        row.update(
            stage=stage,
            error=type(err).__name__,
            reason=str(err)
            .splitlines()[0][:260]
            .replace(str(ROOT), "<project>")
            .replace(str(Path.home()), "~"),
        )
    fixture.verify(name)
    return row


def timed(name, mode):
    fixture.verify(name)
    base = fixture.CACHE / "project" / name
    os.chdir(base)
    plan = fixture.PLAN
    case = plan["models"][name]
    n = max(case["inputs"])
    args = fixture.batch(name, n, plan["seed"])
    config = dict(case["config"], dtype="float32", attn_implementation="sdpa")
    sync = torch.mps.synchronize
    with ExitStack() as stack:
        if mode == "compiled":
            # Same pinned input, checkpoint, dtype and output. Different attention implementation.
            from metalport.compiler import use_compiler
            import metalport

            stack.enter_context(use_compiler(transformers_fp32=True))
            state = stack.enter_context(metalport.enable("mps", root=base))
            model = fixture.build(name, case["config"]).eval()
        else:
            # Give every adapter the same portable model, already loaded on CPU.
            model = fixture.build(name, config).eval()
            if mode in PINS:
                adapter(mode)
            elif mode == "metalport":
                import metalport

                stack.enter_context(metalport.enable("mps", root=base))
            else:
                assert mode == "native"
        move = (lambda x: x.to("mps")) if mode == "native" else (lambda x: x.cuda())
        model = move(model)
        args = tuple(map(move, args))
        assert all(p.is_mps and p.dtype == torch.float32 for p in model.parameters())

        def forward():
            result = model(*args, use_cache=False).logits
            sync()
            return result

        for _ in range(5):
            y = forward()
        elapsed = []
        for _ in range(21):
            start = time.perf_counter_ns()
            y = forward()
            elapsed.append((time.perf_counter_ns() - start) / 1e6)
        assert y.is_mps and y.dtype == torch.float32 and y.isfinite().all().item()
        if mode == "compiled":
            assert state.counts["compiler/fx_attention"] == model.config.num_hidden_layers * 26
        arr = y.cpu().contiguous().numpy()
        return dict(
            name=name,
            mode=mode,
            n=n,
            ms=elapsed,
            median_ms=statistics.median(elapsed),
            shape=list(arr.shape),
            sha256=hashlib.sha256(arr.tobytes()).hexdigest(),
            top1=arr.argmax(-1).tolist()[0],
        )


@torch.inference_mode()
def main(name, mode, trial):
    assert torch.backends.mps.is_available() and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    row = support(name, mode) if trial == "support" else timed(name, mode)
    (OUT / f"{trial}-{name}-{mode}.json").write_text(json.dumps(row, indent=2) + "\n")
    print(
        "RESULT",
        name,
        mode,
        row.get("reason", row.get("median_ms", row.get("completed"))),
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
