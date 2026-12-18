"""Run the fixed compatibility suites on an Apple GPU. No upstream host imports."""

import argparse
import ast
import json
import operator
import os
from pathlib import Path
import re
import sys

import torch
from torch.nn import functional as F
import numpy as np
import metalport
from metalport.compiler import cuda, TritonKernel, use_compiler, compile_attention
from metalport.runtime import session
from metalport.extension_ops import load_inline
if __package__:
    from .fetch import LOCK, LOCK_SHA, CACHE, digest, check, fixture
else:
    from fetch import LOCK, LOCK_SHA, CACHE, digest, check, fixture

TARGET = dict(U01=95, U02=95, U03=45, U04=48, U07=99)


def compare(y, gold, atol=3e-5, rtol=3e-5):
    if not y.is_mps or gold.device.type != "cpu" or not gold.numel():
        raise ValueError("Expected Metal result and CPU reference")
    actual = y.cpu()
    torch.testing.assert_close(actual, gold, atol=atol, rtol=rtol)
    return float((actual - gold).abs().max())


def sample(case, rand, n):
    p = case["problem"]
    a, b = rand(n, n), rand(n, n)
    if p == 3:
        a, b = rand(2, n, n), rand(2, n, n)
    if p == 4:
        b = rand(n, 1)
    if p == 12:
        a = rand(n)
    if p == 13:
        a, b = a + a.T, b + b.T
    if p == 14:
        a, b = a.triu(), b.triu()
    if p == 15:
        a, b = a.tril(), b.tril()
    if p < 19 and p != 5:
        gold = a.T if p in (16, 18) else a[:, None] if p == 12 else a
        return [a, b], [], gold * b if p == 12 else gold @ (b.T if p in (17, 18) else b)
    x, y = rand(7, n + 5) * 2, rand(7, n + 5)
    scalars = {5: [0.75], 96: [1.0], 20: [0.125], 31: [1.125], 32: [-1.0, 1.0]}.get(p, [])
    gelu = "tanh" if "tanh" in case["device"] or p == 88 else "none"
    fn = {
        5: lambda: 0.75 * x,
        19: lambda: x.relu(),
        20: lambda: F.leaky_relu(x, 0.125),
        21: lambda: x.sigmoid(),
        22: lambda: x.tanh(),
        25: lambda: F.silu(x),
        26: lambda: F.gelu(x, approximate=gelu),
        27: lambda: F.selu(x),
        28: lambda: F.hardsigmoid(x),
        29: lambda: F.softplus(x),
        30: lambda: F.softsign(x),
        31: lambda: F.elu(x, 1.125),
        32: lambda: x.clamp(-1, 1),
        88: lambda: F.gelu(x, approximate="tanh"),
        94: lambda: (x - y).square(),
        96: lambda: F.smooth_l1_loss(x, y, reduction="none"),
        100: lambda: (1 - x * y).relu(),
    }
    return [x, y] if p >= 94 else [x], scalars, fn[p]()


def kernel(case, seed, ext=False):
    src = case["device"]
    if ext:
        opts = case["options"]
        fn = getattr(
            load_inline(cpp_sources=case["cpp"], cuda_sources=case["src"], **opts),
            opts["functions"][0],
        )
    else:
        fn = cuda(src, case["name"])
    gen = torch.Generator().manual_seed(seed)
    errors = []
    for n in (32, 64):
        arrays, scalars, gold = sample(case, lambda *s: torch.randn(s, generator=gen), n)
        inputs = [x.to("mps") for x in arrays]
        if ext:
            y = fn(*inputs, *scalars[: case["cpp"].count("float")])
        else:
            y = torch.zeros_like(gold, device="mps")
            # Match the layout supplied by the upstream host wrapper.
            if any(a.endswith(" B_T") for a in case["args"]):
                inputs[1] = inputs[1].T.contiguous()
            buffers = iter(inputs + [y])
            nums = iter(scalars)
            p = case["problem"]
            args = [
                next(buffers)
                if "*" in arg
                else next(nums)
                if "float" in arg
                else 2
                if "batch" in arg.lower()
                else n
                if p < 19 and p != 5
                else y.numel()
                for arg in case["args"]
            ]
            grid, block, shared = ((y.numel() + 255) // 256,), (256,), 0
            if "threadIdx.y" in src:
                d = 32 if re.search(r"(?:TILE_SIZE|BLOCK_SIZE)\s*=?\s*32\b", src) else 16
                grid, block = (n // d, n // d, 2 if p == 3 else 1), (d, d)
            elif "extern __shared__" in src:
                grid, shared = (n, 1), n * 4
            elif p == 12 and "row < N" in src:
                grid = (1,)
            fn.launch(grid, block, args, shared_mem=shared)
        errors.append(compare(y, gold))
    return max(errors)


OPS = {
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.Lt: operator.lt,
    ast.Gt: operator.gt,
    ast.LtE: operator.le,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


def oracle(case, seed, *, sampler=None, finite=True):
    """Vectorize the straight-line lane expressions in NumPy without eval."""
    n = case["n"]
    env = {"XBLOCK": 128, "out_ptr0": 0, **{f"in_ptr{i}": 0 for i in range(case["inputs"])}}
    buffers = {}
    gold = np.full(n, np.nan, np.float32)

    def value(t):
        if isinstance(t, ast.Name):
            return env[t.id]
        if isinstance(t, ast.Constant):
            return t.value
        if isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Slice):
            return value(t.value)
        if isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.USub):
            return -value(t.operand)
        if isinstance(t, ast.BinOp):
            return OPS[type(t.op)](value(t.left), value(t.right))
        if isinstance(t, ast.Compare):
            return OPS[type(t.ops[0])](value(t.left), value(t.comparators[0]))
        if isinstance(t, ast.Call):
            f = ast.unparse(t.func)
            if f == "tl.program_id":
                return 0
            if f == "tl.arange":
                return np.arange(n)
            if f == "tl.broadcast_to":
                return np.broadcast_to(value(t.args[0]), (n,))
            args = [value(a) for a in t.args]
            if f == "tl.where":
                return np.where(*args).astype(np.float32)
            if f == "tl.sigmoid":
                return 1 / (1 + np.exp(-args[0]))
            if f == "tl.load":
                (ptr,) = [
                    k.id
                    for k in ast.walk(t.args[0])
                    if isinstance(k, ast.Name) and k.id.startswith("in_ptr")
                ]
                ix = args[0]
                length = int(np.max(ix)) + 1
                if not (0 <= np.min(ix) and length <= 2**24):
                    raise ValueError("Invalid load")
                if ptr not in buffers or len(buffers[ptr]) < length:
                    buffers[ptr] = sampler(seed + int(ptr[6:]),length) if sampler else (
                        np.random.default_rng(seed + int(ptr[6:]))
                        .uniform(-0.97, 1.13, length)
                        .astype("f")
                    )
                return buffers[ptr][ix]
            if f == "tl.store":
                gold[args[0]] = args[1]
                return
        raise ValueError(ast.dump(t)[:160])

    for stmt in ast.parse(case["src"]).body[0].body:
        result = value(stmt.value)
        if isinstance(stmt, ast.Assign):
            env[stmt.targets[0].id] = result
    if finite and not np.isfinite(gold).all():
        raise ValueError("Nonfinite oracle")
    return [
        torch.from_numpy(buffers[f"in_ptr{i}"]) for i in range(case["inputs"])
    ], torch.from_numpy(gold)


def triton(case, seed, artifact):
    check("import triton\nimport triton.language as tl\n" + case["src"], artifact["digest"])
    inputs, gold = oracle(case, seed)
    n = case["n"]
    y = torch.full_like(gold, float("nan"), device="mps")
    TritonKernel(artifact)[((n + 127) // 128,)](*[t.to("mps") for t in inputs], y, n, XBLOCK=128)
    return compare(y, gold)


def attention(case, seed):
    b, h, g, m, n, d, v = [case[x] for x in ("b", "h", "kv", "m", "n", "d", "dv")]
    dtype = getattr(torch, case["dtype"])
    gen = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(shape, generator=gen).to(dtype)

    q, k, z = rand(b, h, m, d), rand(b, g, n, d), rand(b, g, n, v)
    bias = rand(h, 19).float()
    ix = torch.randint(-18, 19, (31,), generator=gen, dtype=torch.int32)
    data, table = bias.to("mps"), ix.to("mps")
    i, j = torch.arange(m)[:, None], torch.arange(n)
    s = q.float() @ k.float().repeat_interleave(h // g, 1).transpose(2, 3) * d**-0.5
    mode = case["mode"]
    shift = n - m
    score = mask = None
    valid = torch.ones(m, n, dtype=torch.bool)
    if mode == "causal":
        mask = lambda b, h, i, j: j <= i + shift
        valid = j <= i + shift
    if mode == "local":
        mask = lambda b, h, i, j: (j >= i + shift - 23) & (j <= i + shift)
        valid = (j - i - shift >= -23) & (j - i - shift <= 0)
    if mode == "alibi":
        score = lambda s, b, h, i, j: s + (j - i) * (h + 1) * 0.003
        s = s + (j - i) * torch.arange(1, h + 1)[:, None, None] * 0.003
    if mode == "softcap":
        score = lambda s, b, h, i, j: torch.tanh(s * 0.5) * 2
        s = 2 * (s / 2).tanh()
    if mode == "document":
        mask = lambda b, h, i, j: (i // 13 == j // 13) & (i % 7 != 3)
        valid = (i // 13 == j // 13) & (i % 7 != 3)
    if mode == "prefix":
        mask = lambda b, h, i, j: (j < 9) | (i >= j)
        valid = (j < 9) | (j <= i)
    if mode == "relative":
        score = lambda s, b, h, i, j: s + data[h, (i - j) % 19]
        s = s + bias[:, (i - j) % 19]
    if mode == "bucket":
        score = lambda s, b, h, i, j: s + data[h, table[((j - i) // 3) % 31]]
        s = s + bias[:, ix[((j - i) // 3) % 31].long()]
    if mode == "sparse":
        mask = lambda b, h, i, j: ((i // 7 + j // 13) % 3 == 0) | (j == i)
        valid = ((i // 7 + j // 13) % 3 == 0) | (i == j)
    s = s.masked_fill(~valid, -torch.inf)
    gold = s.softmax(-1).nan_to_num() @ z.float().repeat_interleave(h // g, 1)
    out, lse = compile_attention(score, mask)(q.to("mps"), k.to("mps"), z.to("mps"), aux=True)
    if not out.is_mps or not lse.is_mps or out.dtype != dtype or out.shape != gold.shape:
        raise ValueError("Attention output mismatch")
    torch.testing.assert_close(
        lse.cpu().float(), torch.stack([s.logsumexp(-1), s.amax(-1)], -1), rtol=2e-5, atol=2e-5
    )
    result = out.float().cpu()
    err = float((result - gold).norm() / gold.norm())
    if (
        result[:, :, ~valid.any(-1)].count_nonzero()
        or not err < {torch.float32: 5e-6, torch.float16: 0.001, torch.bfloat16: 0.008}[dtype]
    ):
        raise ValueError(f"Attention L2 {err}")
    return err


def runtime():
    root = Path(metalport.__file__).parent
    return digest(
        "".join(
            str(p.relative_to(root)) + digest(p.read_bytes())
            for p in sorted(root.rglob("*"))
            if p.suffix in (".py", ".metal")
        )
    )


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output", type=Path)
    ap.add_argument("suites", nargs="*")
    ap.add_argument(
        "--seed", type=int, default=1729, help="Override only for supplementary stress runs"
    )
    args = ap.parse_args()
    if os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0" or not torch.backends.mps.is_available():
        sys.exit("Requires Metal with fallback explicitly disabled")
    torch.set_num_threads(1)
    lock = json.loads(check(LOCK.read_bytes(), LOCK_SHA))
    harness = digest("".join(digest(p.read_bytes()) for p in sorted(LOCK.parent.glob("*.py"))))
    report = dict(
        lock=LOCK_SHA,
        harness=harness,
        seed=args.seed,
        torch=str(torch.__version__),
        numpy=np.__version__,
        runtime=runtime(),
        implicit_fallback=False,
        suites={},
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    for suite in args.suites or TARGET:
        items = (
            lock[suite] if suite == "U07" else json.loads((CACHE / f"{suite}.json").read_bytes())
        )
        if suite == "U02":
            data = (CACHE / "exports.json").read_bytes()
            report["artifacts"] = digest(data)
            exports = json.loads(data)
        rows = []
        for i, (case, ref) in enumerate(zip(items, lock[suite], strict=True)):
            if any(case[k] != v for k, v in ref.items()):
                raise ValueError("Fixture metadata mismatch")
            if suite != "U07":
                check(case["src"], ref["digest"])
            if suite in ("U01", "U03"):
                check(case["device"], ref["unit"])
                check(case["cpp"], ref["declaration"])
            if suite == "U03" and case["options"] != fixture(ref)["options"]:
                raise ValueError("Build options changed")
            seed = args.seed + i * 31
            row = dict(index=i, passed=False)
            try:
                with session("mps") as counts, use_compiler():
                    if suite == "U01":
                        err = kernel(case, seed)
                    if suite == "U02":
                        err = triton(case, seed, exports[i])
                    if suite == "U03":
                        err = kernel(case, seed, True)
                    if suite == "U04":
                        if __package__:
                            from .raw import raw
                        else:
                            from raw import raw

                        err = raw(case, seed, compare)
                    if suite == "U07":
                        err = attention(case, seed)
                    torch.mps.synchronize()
                    calls = counts.get(
                        "compiler/fx_attention" if suite == "U07" else "compiler/llvm_metal", 0
                    )
                    if calls < (2 if suite in ("U01", "U03") else 1):
                        raise RuntimeError(f"Unconfirmed route {counts}")
                    row.update(passed=True, error=err, calls=calls)
            except Exception as exc:
                row.update(reason=type(exc).__name__ + ": " + str(exc)[:540])
            rows.append(row)
        passes = sum(x["passed"] for x in rows)
        print(suite, passes, "/", len(rows), flush=True)
        report["suites"][suite] = dict(
            target=TARGET[suite], passes=passes, met=passes >= TARGET[suite], rows=rows
        )
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    if any(x["passes"] < x["target"] for x in report["suites"].values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
