"""Compare resident inference candidates. Selection is local to the supplied cases."""
import math
from statistics import median
from time import perf_counter
import torch
from .runtime import session, synchronizer


def _error(ref, out):
    if not isinstance(out, torch.Tensor) or (ref.shape,ref.dtype,ref.device)!=(out.shape,out.dtype,out.device):
        return {"rejected":"output contract"}
    # Bound temporary host memory even for long video clips.
    peak = diff_norm = ref_norm = 0.
    for a,b in zip(ref.reshape(-1).split(1<<20),out.reshape(-1).split(1<<20)):
        a = a.cpu().double()
        diff = (a-b.cpu().double()).abs()
        if not diff.isfinite().all():
            return {"rejected":"nonfinite output"}
        peak = max(peak,diff.max().item())
        diff_norm = math.hypot(diff_norm,diff.norm().item())
        ref_norm = math.hypot(ref_norm,a.norm().item())
    return {"max_abs":peak, "relative_l2":diff_norm/max(ref_norm,1.e-30)}


def select(candidates, cases, device, *, reference, max_relative_l2, max_abs,
           repeats=6, min_speedup=1.03, accept=None):
    """Evaluate named callables on each case with equal weight per case.

    Each callable accepts one case and returns a floating tensor. Keep the
    original if validation fails or no candidate clears the minimum speedup.
    accept(case, ref, output) can impose an additional task-specific gate.
    All candidates must be deterministic and independent of evaluation order.
    """
    cases = tuple(cases)
    if (not cases or reference not in candidates or repeats<2 or min_speedup<1
            or not all(math.isfinite(v) and v>=0 for v in (max_abs,max_relative_l2,min_speedup))):
        raise ValueError("Invalid tuning arguments")
    rows = {k:dict(errors=[],warm_ms=[]) for k in candidates}
    dev = torch.device(device)
    sync = synchronizer(dev)
    with session(dev):
        for case in cases:
            ref = candidates[reference](case)
            if (not isinstance(ref,torch.Tensor) or not ref.is_floating_point() or not ref.numel()
                    or ref.device.type!=dev.type or not ref.isfinite().all().item()):
                raise ValueError("Invalid reference output")
            ref = ref.clone()
            for name,fn in candidates.items():
                row = rows[name]
                if "rejected" in row or name==reference:
                    continue
                out = fn(case)
                err = _error(ref,out)
                row["errors"].append(err)
                if "rejected" in err:
                    row["rejected"]=err["rejected"]
                elif err["relative_l2"]>max_relative_l2 or err["max_abs"]>max_abs:
                    row["rejected"]="error tolerance"
                elif accept is not None and not accept(case,ref,out):
                    row["rejected"]="task metric"
                del out
            del ref
        valid = [k for k,row in rows.items() if "rejected" not in row]
        for case in cases:
            for name in valid:
                candidates[name](case)
                rows[name]["warm_ms"].append([])
            sync()
            for i in range(repeats):
                for name in (valid if i%2==0 else reversed(valid)):
                    sync()
                    t=perf_counter()
                    value=candidates[name](case)
                    sync()
                    rows[name]["warm_ms"][-1].append(1000*(perf_counter()-t))
                    del value
    for name in valid:
        rows[name]["medians_ms"] = list(map(median,rows[name]["warm_ms"]))
        rows[name]["total_ms"] = sum(rows[name]["medians_ms"])
    best = min(valid,key=lambda k:rows[k]["total_ms"])
    for name in valid:
        rows[name]["speedup"]=rows[reference]["total_ms"]/rows[name]["total_ms"]
    chosen = best if rows[best]["speedup"]>=min_speedup else reference
    return dict(selected=chosen,reference=reference,results=rows,
                limits=dict(max_abs=max_abs,max_relative_l2=max_relative_l2,min_speedup=min_speedup))
