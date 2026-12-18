"""Numerical tests for additional CNTK sparse kernels with pinned header context."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import torch

import metalport
from benchmarks.field.corpus import source
from benchmarks.field.run import compile_entry
from benchmarks.field.sparse import COMMON, TENSOR, records
from benchmarks.field.verify import entry_name
from metalport import cupy_ops as cp
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler

I32 = torch.int32
rand = torch.randn
z = torch.zeros_like


def launch(n):
    return ((n + 31) // 32,), (32,)


def updates(large):
    h, w = (19, 17) if large else (5, 4)
    n, k = h * w, h // 2
    cols = torch.randperm(h, dtype=I32)[:k]
    mapping = torch.full((h,), -1, dtype=I32)
    mapping[cols] = torch.arange(k, dtype=I32)
    v = rand(k, w)
    grad = torch.zeros(h, w)
    grad[cols] = v
    avg = torch.rand(h, w) + 0.25
    mom, x = rand(2, h, w)
    a = avg.clone()
    a[cols] += v.square()
    multiplier = (a[cols] + 1e-16).rsqrt()
    yield (
        753,
        [avg, w, v, cols, z(v), True, w, k * w],
        {0: a, 2: v * multiplier, 4: multiplier},
        *launch(k * w),
    )
    trans = avg.T.contiguous()
    yield (
        753,
        [trans, h, v, cols, z(v), False, w, k * w],
        {0: a.T, 2: v * multiplier, 4: multiplier},
        *launch(k * w),
    )
    new = 0.75 * avg + 0.25 * grad.square()
    mul = (0.5 * new.rsqrt()).clamp_max(10)
    first = 0.5 * mom + 0.5 * grad * mul
    args = [n, v, mapping, w, avg, mom, x, 0.125, 0.5, 0.75, 0.5]
    yield 755, [*args, 0.5], {4: new, 5: first, 6: x - 0.125 * first}, (1,), (32,)
    yield (
        757,
        [avg, mom, x, v, mapping, w, n],
        {0: grad.square(), 1: z(mom), 2: torch.full_like(x, 0.02)},
        *launch(n),
    )
    sign = mom.sign()
    steps = torch.rand(h, w)
    scale = torch.where(
        sign * grad > 0, (steps * 1.5).clamp_max(1), (steps * 0.5).clamp_min(0.1)
    )
    factor = scale / (new + 0.001).sqrt()
    yield (
        759,
        [avg, sign, steps, v, mapping, w, n, 0.75, 1.5, 1.0, 0.5, 0.1, 0.001, x, z(x)],
        {0: new, 1: grad.sign(), 2: scale, 3: factor[cols] * v, 14: factor},
        *launch(n),
    )
    first = 0.5 * (mom + grad)
    for adamax in (False, True):
        updated = torch.maximum(0.75 * avg, grad.abs()) if adamax else new
        denom = updated if adamax else updated.sqrt() + 0.001
        yield (
            845,
            [*args, 0.001, 0.5, adamax],
            {4: updated, 5: first, 6: x - 0.0625 * first / denom},
            (1,),
            (32,),
        )
    timestamps = torch.randint(0, 16, (h,), dtype=I32)
    decay = 0.75 ** (15 - timestamps[cols, None])
    acc = avg.clone()
    acc[cols] = 0.75 * decay * avg[cols] + 0.25 * v.square()
    hist = mom.abs()
    prev = hist[cols] * decay
    delta = -v * ((prev + 0.001) / (acc[cols] + 0.001)).sqrt()
    next_hist = hist.clone()
    next_hist[cols] = 0.75 * prev + 0.25 * delta.square()
    out = x.clone()
    out[cols] += 0.125 * delta
    yield (
        847,
        [k * w, v, cols, w, avg, hist, x, 0.125, 0.75, 0.001, timestamps, 16],
        {4: acc, 5: next_hist, 6: out},
        *launch(k * w),
    )
    target = timestamps.clone()
    target[cols] = 16
    yield 859, [k, cols, timestamps, 16], {2: target}, *launch(k)


def csc(x):
    col, row = x.nonzero(as_tuple=True)
    starts = torch.nn.functional.pad(
        torch.count_nonzero(x, dim=1).cumsum(0), (1, 0)
    ).int()
    return x[col, row], row.int(), starts


def matrices(large):
    n, m = (18, 48) if large else (4, 12)
    mask = torch.rand(n, m) > 0.6
    mask[1] = False
    mask[0, 0] = True
    x = torch.where(mask, rand(n, m), 0.0)
    val, row, ptr = csc(x)
    nz = val.numel()
    b = rand(n, m)
    a = x.view(n, 2, 3, m // 12, 2).transpose(1, 3).contiguous().view(n, m)
    shuffled = csc(a)
    yield (
        748,
        [val, row, ptr, z(val), z(row), z(ptr), 2, m // 12, 3, 2, n, nz],
        dict(enumerate(shuffled, 3)),
        *launch(nz),
    )
    for dim in (0, 1):
        out = (x * b).sum(dim)
        yield (
            781,
            [z(out), val, row, ptr, b, m, n, bool(dim)],
            {0: out},
            *launch(out.numel()),
        )
    good = torch.ones(4, dtype=torch.int64)
    yield 796, [row, ptr, m, n, nz, good], {5: good}, *launch(n)
    bad = row.clone()
    bad[0] = m
    yield 796, [bad, ptr, m, 1, nz, good], {5: torch.tensor([-3, 0, m, m])}, (1,), (1,)
    # Multiple threads read the first entry while lane zero mutates it.
    # Exercise a single column without assigning semantics to that race.
    yield (
        797,
        [torch.tensor([5, 13], dtype=I32), 1, 8],
        {0: torch.tensor([0, 8], dtype=I32)},
        (1,),
        (1,),
    )
    k, steps, f = 6, 3, 5
    weights = rand(k, f)
    init = rand(n, steps, f)
    window = x.unfold(1, k, 2)[:, :steps]
    for tr in (False, True):
        w = weights.T.contiguous() if tr else weights
        ordered = (
            window.reshape(n, steps, 3, 2).transpose(-1, -2).reshape(n, steps, k)
            if tr
            else window
        )
        out = 0.5 * (ordered @ weights) + 0.25 * init
        yield (
            798,
            [f, k, n, 2, steps, 1, tr, 0.5, w, tr, val, row, ptr, 0.25, init],
            {14: out},
            *launch(n * steps * f),
        )
        v, j, q = csc(x.T.contiguous())
        single = z(x)
        single[:, 4] = x[:, 4]
        other = single.unfold(1, k, 2)[:, :steps]
        if tr:
            other = other.reshape(n, steps, 3, 2).transpose(-1, -2).reshape(n, steps, k)
        yield (
            799,
            [f, k, n, 2, steps, 1, tr, 4, 0.5, w, tr, v, j, q, init],
            {14: init + 0.5 * (other @ weights)},
            *launch(steps * f),
        )
    v = rand(n)
    scaled = torch.where(mask, 0.5 * x * v[:, None] + 0.25 * b, b)
    yield 801, [0.5, val, ptr, row, v, 0.25, b, m, n], {6: scaled}, *launch(n)
    newcols = torch.randperm(n, dtype=I32)[:-1].contiguous()
    newmap = torch.full((n,), -1, dtype=I32)
    newmap[newcols] = torch.arange(n - 1, dtype=I32)
    oldmap = torch.arange(n, dtype=I32)
    oldmap[::2] = -1
    moved = x.clone()
    moved[::2] = 0
    yield (
        802,
        [m, n, oldmap, x, newmap, b[:-1], z(newcols)],
        {5: moved[newcols], 6: newcols},
        *launch(n),
    )
    _, r, c = csc(x.reshape(n * 2, m // 2))
    yield 803, [m, n, m // 2, n * 2, row, ptr, z(r), z(c)], {6: r, 7: c}, *launch(2 * n)
    active = row.unique()
    mark = torch.full((m,), -1, dtype=I32)
    marked = mark.clone()
    marked[active] = -2
    yield 804, [active, mark, len(active)], {1: marked}, *launch(len(active))
    mark[-1] = -2
    resolved = mark.clone()
    resolved[-1] = 0
    # _determineBlockIds casts the size_t* to unsigned int* and only
    # increments the low word. Pass exactly eight bytes in the atomic ABI.
    yield (
        805,
        [torch.zeros(1, dtype=I32), mark, m, torch.zeros(2, dtype=I32)],
        {
            0: torch.tensor([m - 1], dtype=I32),
            1: resolved,
            3: torch.tensor([1, 0], dtype=I32),
        },
        *launch(m),
    )
    weights = rand(n, 7)
    perm = torch.randperm(m, dtype=I32)
    dest = rand(m, 7)
    expected = dest.clone()
    expected[perm] += 0.5 * x.T @ weights
    yield (
        806,
        [0.5, weights, 7, n, val, row, ptr, perm, dest],
        {8: expected},
        *launch(weights.numel()),
    )
    # One scalar per block and one owner per blockId2Col store.
    order = torch.randperm(m, dtype=I32)
    ptr2 = torch.tensor([0, m], dtype=I32)
    yield (
        807,
        [
            0.5,
            torch.tensor([1.5]),
            1,
            1,
            b[0],
            torch.arange(m, dtype=I32),
            ptr2,
            order,
            z(b[0]),
            z(order),
        ],
        {8: 0.75 * b[0, order.argsort()], 9: order.argsort().int()},
        *launch(1),
    )
    y = b.clone()
    y[newcols] += 0.5 * x[:-1]
    yield (
        808,
        [0.5, True, m, n, n - 1, x[:-1], newcols, b],
        {7: y},
        *launch((n - 1) * m),
    )
    y = b.clone()
    y[:, perm] += 0.5 * x
    yield 808, [0.5, False, m, n, m, x.T.contiguous(), perm, b], {7: y}, *launch(n * m)


def labels(large):
    n, d, v = (7, 15, 48) if large else (2, 5, 3)
    w = 2 * v
    x = rand(n, d) * 0.25
    weight = rand(d, w) * 0.25
    labels = torch.randint(v, (n, 2), dtype=I32)
    labels[:, 1] += v
    classes = torch.tensor([0.0, float(v)])
    groups = torch.zeros(v)
    pointers = torch.arange(n + 1, dtype=I32) * w
    starts = torch.arange(2 * n) * v
    rows = torch.arange(w, dtype=I32).repeat(n, 1)
    scores = x @ weight
    # The label kernels redundantly store row IDs. Keep one writer per row.
    yield (
        809,
        [
            v,
            x,
            d,
            weight,
            w,
            2 * n,
            labels,
            starts,
            classes,
            groups,
            z(scores),
            z(rows),
            z(pointers),
        ],
        {10: scores, 11: rows, 12: pointers},
        (n * w,),
        (1,),
    )
    logp = scores.reshape(n, 2, v).log_softmax(2).view(n, w)
    selected = logp.gather(1, labels.long())
    signed = logp.scatter(1, labels.long(), -selected)
    yield (
        810,
        [2 * n, n * w, labels, starts, rows, scores, torch.zeros(1)],
        {5: signed, 6: -selected.sum().view(1)},
        (2 * n,),
        (32,),
    )
    yield (
        812,
        [signed, rows, pointers, weight, w, z(x), d],
        {5: signed @ weight.T},
        (n * d,),
        (16,),
    )
    blocks = signed[..., None] * x[:, None, :]
    yield (
        819,
        [
            signed,
            rows,
            pointers,
            n,
            v,
            labels,
            starts,
            classes,
            groups,
            x,
            d,
            z(blocks),
            z(rows),
        ],
        {11: blocks, 12: rows},
        (n * w,),
        (1,),
    )
    for bycol in [True, False]:
        lhs = rand(n, d) if bycol else rand(d, n)
        p = torch.randperm(lhs.size(0), dtype=I32)
        rhs = rand(n, d)
        ref = rhs.clone() if bycol else rhs.T.clone()
        ref[p] = 0.25 * lhs + 0.75 * ref[p]
        yield (
            821,
            [0.75, bycol, d, n, len(p), lhs, p, rhs, 0.25],
            {5: ref[p], 7: ref if bycol else ref.T},
            *launch(lhs.numel()),
        )
    ids = torch.randint(-1, v + 1, (n, d), dtype=I32)
    ok = (ids >= 0) & (ids < v)
    cols = torch.arange(n + 1, dtype=I32) * d
    values = ids.float()
    yield (
        856,
        [values, z(cols), z(ids), z(values), v, d, n * d],
        {
            1: cols,
            2: ids.masked_fill(~ok, 0) * d + torch.arange(d, dtype=I32),
            3: ok.float(),
        },
        *launch(n * d),
    )
    diag = torch.arange(d, dtype=I32)
    ptr = torch.arange(d + 3, dtype=I32).clamp_max(d)
    for idx, arg in ((857, 1.25), (858, rand(d))):
        yield (
            idx,
            [arg, z(ptr), z(diag), torch.zeros(d), d, d + 3],
            {1: ptr, 2: diag, 3: torch.ones(d) * arg},
            *launch(d + 3),
        )


def check(k, args, want, grid, block, cupy):
    # Exercise storage offsets and check untouched guard elements.
    base = {}
    inputs = list(args)
    for j, x in enumerate(args):
        if not torch.is_tensor(x):
            continue
        buffer = torch.full((x.numel() + 7,), -751, dtype=x.dtype, device="mps")
        y = buffer[3:-4].view(x.shape)
        y.copy_(x)
        base[j] = buffer
        inputs[j] = cp.asarray(y) if cupy else y
    if cupy:
        k(grid, block, tuple(inputs))
    else:
        k.launch(grid, block, inputs)
    peak = 0.0
    for j, buf in base.items():
        memory = buf.cpu()
        assert (memory[:3] == -751).all() and (memory[-4:] == -751).all()
        ref = want.get(j, args[j])
        out = memory[3:-4].view(ref.shape)
        tol = 3e-5 if ref.is_floating_point() and j in want else 0.0
        torch.testing.assert_close(out, ref, atol=tol, rtol=tol)
        peak = max(peak, float((out - ref).abs().max()))
    return peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=962000)
    parser.add_argument("--count", type=int, default=2)
    a = parser.parse_args()
    assert (
        __debug__
        and torch.backends.mps.is_available()
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    )
    torch.set_num_threads(1)
    info = runtime_info(torch)
    rows = records(full=True)
    passed, failed, errors = Counter(), Counter(), Counter()
    details = {}
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        direct = {r["pool_id"]: compile_entry(r) for r in rows}
        modules = {
            r["pool_id"]: cp.RawModule(
                code=source(r), name_expressions=(entry_name(r),)
            ).get_function(entry_name(r))
            for r in rows
        }
        for j in range(a.count):
            torch.manual_seed(a.seed + j)
            for fun in (updates, matrices, labels):
                for i, *args in fun(j % 2):
                    for cupy, k in ((False, direct[i]), (True, modules[i])):
                        key = ("cupy/" if cupy else "direct/") + str(i)
                        start = state.counts["compiler/llvm_metal"]
                        try:
                            error = check(k, *args, cupy)
                            if cupy:
                                assert state.counts["compiler/llvm_metal"] == start + 1
                            passed[key] += 1
                            errors[key] = max(errors[key], error)
                        except Exception as exc:
                            if key not in details:
                                details[key] = str(exc)[:330]
                                print(
                                    key, type(exc).__name__, str(exc)[:148], flush=True
                                )
                            failed[key] += 1
            if j % 100 == 0:
                print(j + 1, passed.total(), failed.total(), flush=True)
    assert info == runtime_info(torch)
    d = dict(
        software=info,
        implicit_fallback=False,
        common_matrix=COMMON,
        tensor_ops=TENSOR,
        seed=a.seed,
        count=a.count,
        passed=passed,
        failed=failed,
        details=details,
        max_abs=errors,
    )
    a.output.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    print(len(passed), passed.total(), failed.total())
    if failed:
        raise SystemExit(1)
    for i in direct:
        for api in ("cupy/", "direct/"):
            assert passed[api + str(i)] == a.count * (
                2 if i in (753, 781, 796, 798, 799, 808, 821, 845) else 1
            )


if __name__ == "__main__":
    main()
