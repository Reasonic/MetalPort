"""Exercise unmodified extension packages and compare against upstream CPU oracles."""

import sys
import json
import torch
import metalport
from importlib import import_module
from pathlib import Path
from unittest.mock import patch
from metalport.compiler import use_compiler


def error(y, r):
    assert y.is_mps
    tol = 0.004 if y.dtype == torch.float16 else 1e-4
    torch.testing.assert_close(y.cpu(), r, atol=tol, rtol=tol)
    return (y.cpu() - r).abs().max().item()


name, mode = sys.argv[1:]
root = Path(".cache/round138").resolve() / name
r = next(root.rglob("setup.py")).parent
dc = name == "InternImage"
det = name == "Deformable-DETR"
sys.path.insert(0, str(root if det else r.parent))
pkg = "models.ops" if det else r.name
torch.manual_seed(138)
rows = []
with (
    use_compiler(),
    metalport.enable("mps", root=root, placement=mode) as state,
    torch.inference_mode(),
):
    f = import_module(
        pkg + ".functions." + ("dcnv3_func" if dc else "ms_deform_attn_func")
    )
    op = f.DCNv3Function if dc else f.MSDeformAttnFunction
    core = f.dcnv3_core_pytorch if dc else f.ms_deform_attn_core_pytorch
    for b, step, c, remove in [
        (2, 1, 4, 0),
        (1, 64, 8, 1),
        (2, 2, 32, 0),
        (2, 1, 7, 0),
    ] + ([(2, 1, 16, 1)] if dc else []):
        with torch.inference_mode(False), torch.enable_grad():
            if dc:
                k = 9 - remove
                x = torch.randn(b, 5, 6, 2 * c)
                locations = torch.randn(b, 5, 6, 4 * k) * 0.3
                w = torch.randn(b, 5, 6, 2, k).softmax(-1).flatten(-2)
                if c == 16:
                    x, locations, w = [t.half().float() for t in (x, locations, w)]
                args = (x, locations, w)
                params = (3, 3, 1, 1, 1, 1, 1, 1, 2, c, 1.0)
                tail = (step, remove)
            else:
                x = torch.randn(b, 18, 2, c)
                locations = torch.rand(b, 7, 2, 2, 3, 2) * 1.2 - 0.1
                w = torch.rand(b, 7, 2, 2, 3)
                args = (
                    x,
                    torch.tensor([[3, 4], [2, 3]]),
                    torch.tensor([0, 12]),
                    locations,
                    w,
                )
                params = ()
                tail = (step,)
            vs = (x, locations, w)
            for a in vs:
                a.requires_grad_(True)
            ref = core(*args, *params, remove) if dc else core(x, args[1], locations, w)
            dy = torch.randn_like(ref)
            if c == 16:
                dy = dy.half().float()
            grads = torch.autograd.grad(ref, vs, dy)
        ins = [a.detach().to("mps") for a in args]
        if c == 16:
            ins = [a.half() for a in ins]
            ref, dy = ref.half(), dy.half()
            grads = [g.half() for g in grads]
        y = op.apply(*ins, *params, *tail)
        errs = [error(y, ref.detach())]
        back = f.DCNv3.dcnv3_backward if dc else f.MSDA.ms_deform_attn_backward
        gs = back(*ins, *params, dy.to("mps"), *tail)
        assert len(gs) == 3
        errs.extend(error(a, r0) for a, r0 in zip(gs, grads))
        rows.append(
            dict(batch=b, step=step, channels=c, dtype=str(y.dtype), errors=errs)
        )
        print(rows[-1], file=sys.stderr)
    from metalport.runtime import Unsupported

    for invalid in (0, -1):
        try:
            op.apply(*ins, *params, invalid, *tail[1:])
        except Unsupported:
            continue
        raise AssertionError("Invalid batch step reached a launch")
    m = import_module(pkg + ".modules." + ("dcnv3" if dc else "ms_deform_attn"))

    def control(*a):
        cpu = [t.cpu() if isinstance(t, torch.Tensor) else t for t in a]
        ret = core(*cpu[:-2], cpu[-1]) if dc else core(cpu[0], cpu[1], cpu[3], cpu[4])
        return ret.to("mps")

    if dc:
        layer = m.DCNv3(channels=32, group=2)
        samples = [(torch.randn(2, 5, 6, 32),)]
    else:
        layer = m.MSDeformAttn(d_model=32, n_levels=2, n_heads=4, n_points=3)
        samples = [
            (
                torch.randn(2, 7, 32),
                torch.rand(2, 7, 2, d),
                torch.randn(2, 18, 32),
                args[1],
                args[2],
                torch.rand(2, 18) < 0.1,
            )
            for d in (2, 4)
        ]
    layer.eval().to("mps")
    layers = []
    for inputs in samples:
        mi = [q.to("mps") for q in inputs]
        y = layer(*mi)
        with patch.object(op, "apply", control):
            ref = layer(*mi)
        layers.append(error(y, ref.cpu()))
    if det:
        cls = import_module("models.deformable_transformer").DeformableTransformer
        net = (
            cls(
                d_model=32,
                nhead=4,
                num_encoder_layers=2,
                num_decoder_layers=2,
                dim_feedforward=64,
                dropout=0.0,
                return_intermediate_dec=True,
                num_feature_levels=2,
            )
            .eval()
            .to("mps")
        )
        src = [torch.randn(2, 32, h, w, device="mps") for h, w in [(5, 6), (3, 4)]]
        masks = [
            torch.zeros(2, *s.shape[2:], device="mps", dtype=torch.bool) for s in src
        ]
        masks[0][0, -1] = True
        feats = (
            src,
            masks,
            [torch.randn_like(s) for s in src],
            torch.randn(9, 64, device="mps"),
        )
        ys = net(*feats)
        with patch.object(op, "apply", control):
            refs = net(*feats)
        layers.extend(error(y, r.cpu()) for y, r in zip(ys, refs) if y is not None)
    assert state.counts["compiler/llvm_metal"] >= 13
    print(
        json.dumps(
            dict(
                project=name,
                mode=mode,
                rows=rows,
                layers=layers,
                counts=dict(state.counts),
            )
        )
    )
