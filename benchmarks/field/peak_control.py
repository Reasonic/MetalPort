"""Diagnose amax discontinuities without changing the independent pass/fail results."""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
from metalport.compiler import attention
from metalport.benchmark import runtime_info
from .gradients import check


def diagnose(row, precise_scores=True):
    # Collect the actual modified scores from the forward pass only.
    # Keep the backward library unchanged. Only for the synthetic panel,
    # where visibility and score programs have no tensor bindings.
    original = attention.dense_decode
    report = dict(seed=row["seed"])
    recorded = []

    def wrap(q, k, v, *args, modifier, buffers, **kw):
        assert not buffers and modifier and kw["aux"] == 2
        b, h, m, _ = q.shape
        n = k.shape[2]
        assert b * h * m * n <= 4 * 1024**2
        # The trace shader stores floats even for FP16 and BF16 queries.
        scores = q.new_full((b, h, m, n), -torch.inf, dtype=torch.float32)
        shader = (
            modifier.replace(
                "#define MP_DECL ", "#define MP_DECL , device float *trace_scores "
            )
            .replace("#define MP_PASS ", "#define MP_PASS , trace_scores ")
            .replace("inline float mp_modify(", "inline float mp_original(")
        )
        shader += f"""
inline float mp_modify(float s,int b,int h,int q,int k MP_DECL) {{
    float value=mp_original(s,b,h,q,k MP_PASS);
    trace_scores[((b*{h}+h)*{m}+q)*{n}+k]=value;
    return value;
}}"""
        recorded.append(scores)
        return original(q, k, v, *args, modifier=shader, buffers=(scores,), **kw)

    def control(scores, safe, stats):
        assert len(recorded) == 1
        logits = recorded[0].cpu()
        assert torch.equal(logits.amax(-1), stats[..., 1].detach().cpu())
        ref = scores.detach()
        assert torch.equal(logits.isfinite(), ref.isfinite())

        def winners(z):
            return z.isfinite() & (z == z.amax(-1, keepdim=True))

        host, device = winners(ref), winners(logits)
        changed = host != device
        # A tied edge can stop winning because another edge moved.
        # Include both sets of winners when measuring that change.
        selected = (host | device) & changed.any(-1, keepdim=True)
        report.update(
            rows=host[..., 0].numel(),
            changed_rows=int(changed.any(-1).sum()),
            changed_edges=int(changed.sum()),
            largest_change=float((ref[selected] - logits[selected]).abs().max())
            if changed.any()
            else 0.0,
        )
        # The only CPU derivative altered here is the choice of winning
        # edges. Score values, local derivatives and dO remain independent.
        weights = device.float() / device.sum(-1, keepdim=True).clamp_min(1)
        return (safe.masked_fill(~device, 0.0) * weights).sum(-1)

    if row["config"].get("native_scores"):
        from metalport.compiler.materialized import _Map

        apply = _Map.apply

        def observe(*args):
            logits = apply(*args)
            recorded.append(logits.detach())
            return logits

        trace = patch.object(_Map, "apply", observe)
    else:
        trace = patch.object(attention, "dense_decode", wrap)
    with trace:
        report["errors"] = check(
            row["config"], row["seed"], precise_scores, peak_control=control
        )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--comparison", action="store_true")
    a = p.parse_args()
    assert __debug__ and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    torch.set_num_threads(1)
    data = dict(software=runtime_info(torch), rows=[])
    for file in a.files:
        if a.comparison:
            from .peak_compare import cases

            panel = json.loads(file.read_bytes())
            assert panel["software"] == data["software"]
            for spec in panel["panels"]:
                if spec["double"]:
                    continue
                configs = dict(cases(spec["group"]))
                for failure in spec["failures"]:
                    seed = failure["seed"]
                    result = diagnose(
                        dict(seed=seed, config=dict(configs[seed], peak=True))
                    )
                    data["rows"].append(result)
                    print("CHECK", result, flush=True)
            continue
        meta = json.loads(file.with_suffix(".meta.json").read_bytes())
        assert (
            meta["software"] == data["software"]
            and meta["peak"]
            and (meta["precise_scores"] or meta.get("native_scores"))
        )
        for line in file.read_text().splitlines():
            row = json.loads(line)
            if "failure" in row:
                result = diagnose(row, meta["precise_scores"])
                data["rows"].append(result)
                print("CHECK", result, flush=True)
    a.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
