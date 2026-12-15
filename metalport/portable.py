"""Evaluate resident Torch inference policies against an independent CPU reference."""
import math
from statistics import median
from time import perf_counter
import torch
from .runtime import synchronizer, Unsupported


def prepare(model, inputs, policy):
    if policy not in ("cpu","mps","half","layout","half_layout","bf16","linear16","conv16"):
        raise ValueError("Unknown inference policy")
    device = "cpu" if policy=="cpu" else "mps"
    dtype = torch.float16 if policy.startswith("half") else torch.bfloat16 if policy=="bf16" else torch.float32
    model.eval().to(device=device,dtype=dtype)
    if policy in ("linear16","conv16"):
        from .precision import Region, apply_regions
        kind = torch.nn.Linear if policy=="linear16" else (torch.nn.Conv1d,torch.nn.Conv2d)
        apply_regions(model,[Region(k) for k,m in model.named_modules() if isinstance(m,kind)])
    data = {k:v.to(device=device,dtype=dtype if v.is_floating_point() else v.dtype) for k,v in inputs.items()}
    if policy.endswith("layout"):
        torch.nn.utils.convert_conv2d_weight_memory_format(model,torch.channels_last)
        data = {k:v.contiguous(memory_format=torch.channels_last) if v.ndim==4 else v for k,v in data.items()}
    return model,data


def measure(fn,device,repeats):
    if repeats<2:
        raise ValueError("Expected at least two repeats")
    sync = synchronizer(device)
    timings = []
    for i in range(repeats+1):
        sync()
        start = perf_counter()
        y = fn()
        sync()
        timings.append(1000*(perf_counter()-start))
        if i == 0:
            if not isinstance(y,torch.Tensor) or y.device.type!=device or not y.numel():
                raise Unsupported("Expected nonempty result on selected device")
    return y.cpu(),dict(first_ms=timings[0],warm_ms=timings[1:],median_ms=median(timings[1:]))


def quality(y,ref,limit,accept):
    if not math.isfinite(limit) or limit<0:
        raise ValueError("Invalid tolerance")
    if not torch.isfinite(ref).all():
        raise ValueError("Invalid reference")
    if ref.shape!=y.shape or not torch.isfinite(y).all():
        return dict(passed=False,reason="shape or finiteness")
    if not ref.is_floating_point():
        return dict(passed=torch.equal(y,ref),exact=torch.equal(y,ref))
    err = float((y.float()-ref.float()).norm()/ref.float().norm().clamp_min(1e-12))
    task = bool(accept(y.float(),ref.float()))
    return dict(relative_l2=err,task_pass=task,passed=err<=limit and task)


def fastest(rows):
    candidates = {k:r["median_ms"] for k,r in rows.items() if k!="cpu" and r.get("passed")
                  and math.isfinite(r["median_ms"]) and r["median_ms"]>0}
    if not candidates:
        raise Unsupported("No validated Metal path")
    best = min(candidates,key=candidates.get)
    if "mps" in candidates and candidates["mps"]<=1.03*candidates[best]:
        return "mps"
    return best
