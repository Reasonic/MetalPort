"""Replay the grouped-convolution regression with identical inputs on two devices."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F


def fixtures():
    # Preserve the RNG sequence of ProgramTests.test_stems_and_static_ranges.
    for seed in (29135, *range(12)):
        torch.manual_seed(seed)
        for dim in (1, 2):
            x = torch.randn((2, 4) + (32,) * dim, device="mps")
            w = torch.randn((6, 2) + (3,) * dim, device="mps") / (2 * 3**dim)**0.5
            bias = torch.randn(6, device="mps")
            inputs = torch.stack([x.normal_().cpu() for _ in range(3)])
            yield f"{seed}_{dim}", (inputs, w.cpu(), bias.cpu())


def forward(x, w, bias):
    conv = F.conv1d if x.ndim == 3 else F.conv2d
    t = conv(x, w, bias, stride=2, groups=2, padding=1)
    z = t.flatten(2).transpose(1, 2).contiguous()
    a, b, c = z.view(2, -1, 3, 2).unbind(2)
    out = F.layer_norm(a + b * c, (2,)).tanh()
    mask = torch.arange(out.size(1), device=x.device) > 8
    return out.masked_fill(mask[None, :, None], -1)


def replay(device, data):
    inputs, w_cpu, bias_cpu = data
    x, w, bias = (t.to(device) for t in (inputs[0], w_cpu, bias_cpu))
    if device == "cuda":
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                forward(x, w, bias)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = forward(x, w, bias)
    else:
        from metalport.graph import capture, capture_with_backend
        graph, result = capture(forward, x, w, bias)
        exact, other = capture_with_backend("aten", forward, x, w, bias)
    for src in inputs:
        x.copy_(src)
        graph.replay()
        eager = forward(x, w, bias)
        if device == "mps":
            exact.replay()
            assert torch.equal(other, eager)
        else:
            assert torch.equal(result, eager)
        ref = forward(src.double(), w_cpu.double(), bias_cpu.double())
        actual, native = result.cpu().double(), eager.cpu().double()
        torch.testing.assert_close(actual, ref, atol=2e-4, rtol=2e-4)
        yield actual.numpy(), dict(
            graph_fp64=float((actual - ref).abs().max()),
            eager_fp64=float((native - ref).abs().max()),
            graph_eager=float((actual - native).abs().max()),
            mismatches=int((~torch.isclose(actual, native, atol=2e-4, rtol=2e-4)).sum()),
        )


@torch.inference_mode()
def main(device, folder, generate=False):
    assert __debug__ and device in ("cuda", "mps")
    torch.set_num_threads(1)
    if device == "cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    else:
        assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    file = folder / "stems.npz"
    if generate:
        assert device == "mps" and not file.exists()
        np.savez(file, **{key + str(i): t.numpy() for key, group in fixtures()
                          for i, t in enumerate(group)})
    rows, values = {}, {}
    with np.load(file, allow_pickle=False) as data:
        for seed in (29135, *range(12)):
            for dim in (1, 2):
                key = f"{seed}_{dim}"
                group = [torch.from_numpy(data[key + str(i)]) for i in range(3)]
                for step, (out, row) in enumerate(replay(device, group)):
                    name = f"{key}_{step}"
                    values[name], rows[name] = out, row
    assert len(rows) == 78
    report = dict(torch=torch.__version__, inputs=hashlib.sha256(file.read_bytes()).hexdigest(),
                  rows=rows)
    prefix = f"stems-{device}-{torch.__version__}"
    np.savez_compressed(folder / (prefix + ".npz"), **values)
    (folder / (prefix + ".json")).write_text(json.dumps(report, indent=2) + "\n")
    print(prefix, len(rows), sum(v["mismatches"] for v in rows.values()),
          max(v["graph_fp64"] for v in rows.values()))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), sys.argv[3:] == ["--generate"])
