"""Compare the unedited TritonBench sine caller on identical FP32 inputs."""

import hashlib
import json
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch


@torch.inference_mode()
def main(device, root):
    source = Path(".cache/macgap/sin_kernel.py").resolve()
    sys.path.insert(0, str(source.parent))
    with ExitStack() as stack:
        if device == "mps":
            import metalport
            from metalport.compiler import use_compiler

            cmd = (sys.executable, "-m", "benchmarks.field.offline_triton")
            stack.enter_context(use_compiler(triton_command=cmd))
            stack.enter_context(metalport.enable("mps", root=source.parent))
            control = stack.enter_context(
                np.load(root / "sine.npz", allow_pickle=False)
            )
        import sin_kernel

        assert len(sin_kernel.result_gold) == 4
        g = torch.Generator().manual_seed(441)
        maximum = torch.finfo(torch.float32).max
        stored = {}
        rows = []
        for name, cpu in [
            ("empty", torch.empty(0)),
            (
                "edges",
                torch.tensor(
                    [
                        -0.0,
                        0.0,
                        -1.0,
                        1.0,
                        maximum,
                        -maximum,
                        float("inf"),
                        float("-inf"),
                        float("nan"),
                        1e-30,
                        -1e-30,
                    ]
                ),
            ),
            ("normal", torch.linspace(-100, 100, 5001)),
            ("wide", torch.randn(4095, generator=g) * 1e22),
            ("boundaries", torch.arange(-2048, 2049) * torch.pi / 2),
        ]:
            if device == "mps":
                cpu = torch.from_numpy(control[name + "-x"])
            y = sin_kernel.call_kernel(cpu.to(device))
            assert y.device.type == device and y.dtype == torch.float32
            actual = y.cpu()
            ref = cpu.double().sin()
            torch.testing.assert_close(
                actual.double(), ref, atol=2e-7, rtol=0, equal_nan=True
            )
            finite = ref.isfinite()

            def error(reference):
                return (
                    float((actual - reference).abs()[finite].max())
                    if finite.any()
                    else 0.0
                )

            row = dict(
                name=name,
                n=len(cpu),
                inputs=hashlib.sha256(cpu.numpy().tobytes()).hexdigest(),
                cpu=error(ref),
            )
            if device == "cuda":
                stored[name + "-x"] = cpu.numpy()
                stored[name] = actual.numpy()
            else:
                cuda = torch.from_numpy(control[name])
                torch.testing.assert_close(
                    actual, cuda, rtol=0, atol=2e-7, equal_nan=True
                )
                row.update(
                    cuda=error(cuda),
                    different=int((actual[finite] != cuda[finite]).sum()),
                )
            rows.append(row)
        if device == "cuda":
            np.savez(root / "sine.npz", **stored)
        report = dict(
            torch=torch.__version__,
            source=hashlib.sha256(source.read_bytes()).hexdigest(),
            rows=rows,
        )
        (root / f"sine-{device}.json").write_text(json.dumps(report, indent=1) + "\n")
        print(rows)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
