"""Original involution kernels and MMCV blocks compared with grouped unfold."""

from common import setup, step, gpu, check, root
import sys
from copy import deepcopy
from types import MethodType
from neighborhood import Saved
import torch
from torch.nn import functional as F


def ref(x, weight, stride):
    b, g, k, _, h, w = weight.shape
    patches = F.unfold(x, k, padding=k // 2, stride=stride).reshape(
        b, g, -1, k, k, h, w
    )
    return (patches * weight.unsqueeze(2)).sum((3, 4)).reshape(b, -1, h, w)


def cpu_forward(self, x):
    weight = self.conv2(self.conv1(x if self.stride == 1 else self.avgpool(x)))
    b, _, h, w = weight.shape
    return ref(
        x,
        weight.view(b, self.groups, self.kernel_size, self.kernel_size, h, w),
        self.stride,
    )


sys.path.insert(0, str(root / "legacy"))
with setup("rednet") as state:
    from mmcls.models.utils import involution_cuda as op
    from mmcls.models.backbones.rednet import RedNet

    for r, title in enumerate(
        (
            "biased forward",
            "input and weight gradients",
            "MMCV block and RedNet backbones",
        ),
        188,
    ):
        with step(state, r, "Involution " + title, "U04") as rows:
            for b, c, h, w, k, s in [(1, 16, 9, 11, 3, 1), (2, 32, 12, 16, 5, 2)]:
                with torch.inference_mode(False), torch.enable_grad():
                    x = torch.randn(b, c, h, w, requires_grad=True)
                    weight = torch.randn(
                        b, c // 16, k, k, h // s, w // s, requires_grad=True
                    )
                    y = ref(x, weight, s)
                    dy = torch.randn_like(y)
                    dx, dw = torch.autograd.grad(y, (x, weight), dy)
                a, z = gpu(x), gpu(weight)
                if r == 188:
                    bias = torch.randn(c)
                    out = op._involution_cuda(a, z, gpu(bias), s, k // 2)
                    errors = [check(out, y + bias.view(1, c, 1, 1))]
                elif r == 189:
                    ctx = Saved()
                    ctx.needs_input_grad = (True, True, False, False, False)
                    op._involution.forward(ctx, a, z, (s, s), (k // 2, k // 2), (1, 1))
                    da, dz = op._involution.backward(ctx, gpu(dy))[:2]
                    errors = [check(da, dx), check(dz, dw)]
                else:
                    net = op.involution(c, k, s).eval()
                    u = net.conv2(
                        net.conv1(x if s == 1 else net.avgpool(x))
                    ).reshape_as(weight)
                    out = net.to("mps")(a)
                    errors = [check(out, ref(x, u, s))]
                rows.append(dict(shape=list(x.shape), stride=s, errors=errors))
            if r == 190:
                for depth in (26, 50):
                    model = RedNet(depth, out_indices=(0, 1, 2, 3))
                    model.eval()
                    cpu = deepcopy(model)
                    for layer in cpu.modules():
                        if isinstance(layer, op.involution):
                            layer.forward = MethodType(cpu_forward, layer)
                    x = torch.randn(1, 3, 96, 96)
                    reference = cpu(x)
                    before = state.counts["compiler/llvm_metal"]
                    got = model.to("mps")(gpu(x))
                    calls = state.counts["compiler/llvm_metal"] - before
                    assert len(got) == 4 and calls == {26: 9, 50: 17}[depth]
                    errors = [
                        check(y, z, 1e-4, 1e-4)
                        for y, z in zip(got, reference, strict=True)
                    ]
                    rows.append(
                        dict(
                            depth=depth,
                            params=sum(p.numel() for p in model.parameters()),
                            calls=calls,
                            errors=errors,
                        )
                    )
