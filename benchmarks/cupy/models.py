"""Full classifier replays, preserving original CuPy backends and CUDA launchers."""

import argparse
import gc
import json
import os
import sys
import traceback
from copy import deepcopy
from functools import partial
from pathlib import Path

import torch

import metalport
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler

# Fixed before the first run. Every entry names a distinct network variant.
RES = (
    "resnet18",
    "resnet34",
    "resnet50",
    "resnet101",
    "resnext50_32x4d",
    "wide_resnet50_2",
)
SPIKES = [
    (prefix + name, kind)
    for prefix, kind in (("spiking_", "ParametricLIF"), ("sew_", "QIF"))
    for name in RES
] + [("spiking_vgg" + str(n) + "_bn", "EIF") for n in (11, 13, 16, 19)]
SAN = [(k, s) for k in (0, 1) for s in ((3, 4, 6, 8, 3), (2, 2, 2, 2, 2))]


def model(i):
    if i < len(SPIKES):
        from spikingjelly.activation_based import functional, neuron
        from spikingjelly.activation_based.model import (
            sew_resnet,
            spiking_resnet,
            spiking_vgg,
        )

        name, kind = SPIKES[i]
        module = (
            sew_resnet
            if name.startswith("sew")
            else spiking_vgg
            if "vgg" in name
            else spiking_resnet
        )
        n = getattr(neuron, kind + "Node")
        opts = dict(cnf="ADD") if module is sew_resnet else {}
        cpu = getattr(module, name)(spiking_neuron=n, store_v_seq=True, **opts).eval()
        for layer in cpu.modules():
            if isinstance(layer, torch.nn.BatchNorm2d) or (
                module is spiking_vgg
                and isinstance(layer, torch.nn.Linear)
                and layer.out_features != 1000
            ):
                layer.bias.uniform_(0.25, 2.25)
        functional.set_step_mode(cpu, "m")
        device = deepcopy(cpu).to("mps")
        functional.set_backend(device, "cupy", n)
        return cpu, device, torch.randn(2, 1, 3, 32, 32), n
    from model.san import san
    from neighborhood import reference

    k, blocks = SAN[i - len(SPIKES)]
    net = san(k, blocks, [3, 7, 7, 7, 7], 1000).eval()
    cpu = deepcopy(net)
    for layer in cpu.modules():
        name = type(layer).__name__.lower()
        if name in ("aggregation", "subtraction", "subtraction2"):
            layer.forward = partial(
                reference,
                name,
                kernel_size=layer.kernel_size[0],
                padding=layer.padding[0],
                pad_mode=layer.pad_mode,
            )
    return cpu, net.to("mps"), torch.randn(1, 3, 128, 128), ()


def compare(i, state):
    torch.manual_seed(234000 + i)
    cpu, net, x, n = model(i)
    ref = cpu(x)
    before = state.counts["compiler/llvm_metal"]
    y = net(x.to("mps"))
    assert y.is_mps
    result = y.cpu()
    assert (
        result.shape == ref.shape
        and result.shape[-1] == 1000
        and (ref.amax(-1) > ref.amin(-1)).all()
    )
    torch.testing.assert_close(result, ref, rtol=1e-4, atol=1e-4)
    assert torch.equal(result.argmax(-1), ref.argmax(-1))
    errors = []
    for a, b in zip(net.modules(), cpu.modules(), strict=True):
        if isinstance(a, n):
            assert a.backend == "cupy" and a.v_seq.is_mps
            torch.testing.assert_close(a.v_seq.cpu(), b.v_seq, rtol=1e-4, atol=1e-4)
            errors.append(float((a.v_seq.cpu() - b.v_seq).abs().max()))
    calls = state.counts["compiler/llvm_metal"] - before
    assert calls > 0 and (not n or calls == len(errors))
    return dict(
        calls=calls,
        params=sum(p.numel() for p in net.parameters()),
        error=float((result - ref).abs().max()),
        state_error=max(errors, default=None),
        classes=result.argmax(-1).flatten().tolist(),
    )


def main():
    from validation.round174.fetch import inputs as san_inputs
    from validation.round204.fetch import inputs as sj_inputs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--mode", choices=["source", "dynamic"], default="source")
    parser.add_argument("--only", type=int, nargs="+")
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        parser.error("Enable assertions and disable MPS fallback")
    san_inputs()
    sj_inputs()
    args.dest.parent.mkdir(exist_ok=True, parents=True)
    # Reuse the independent SAN CPU reference from round 174.
    sys.path.insert(0, str(Path("validation/round174").resolve()))
    sys.argv[1:] = [args.mode, str(args.dest.parent)]
    report = dict(
        software=runtime_info(torch), mode=args.mode, implicit_fallback=False, rows=[]
    )
    for start, items, path in (
        (0, SPIKES, ".cache/round204"),
        (len(SPIKES), SAN, ".cache/round174/SAN"),
    ):
        root = Path(path).resolve()
        sys.path.insert(0, str(root))
        with (
            use_compiler(),
            metalport.enable("mps", root=root, placement=args.mode) as state,
            torch.inference_mode(),
        ):
            for i, spec in enumerate(items, start):
                if args.only and i not in args.only:
                    continue
                row = dict(id=i, model=spec)
                try:
                    row.update(compare(i, state), passed=True)
                except Exception as exc:
                    traceback.print_exc()
                    row.update(
                        passed=False,
                        reason=type(exc).__name__ + " " + str(exc).split("\n")[0][:160],
                    )
                report["rows"].append(row)
                print(i, spec, row.get("reason", "pass"), flush=True)
                args.dest.write_text(
                    json.dumps(report, indent=2, allow_nan=False) + "\n"
                )
                gc.collect()
                torch.mps.empty_cache()


if __name__ == "__main__":
    main()
