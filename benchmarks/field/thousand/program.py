"""Restricted interpretation of the selected ATen/Inductor pointwise operations.

Only the device function is used. No Python from the archived models is run.
"""

from pathlib import Path
import os
import json
import hashlib
import ast
import operator
import re
import numpy as np

BIN = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
CMP = {
    ast.Gt: operator.gt,
    ast.Lt: operator.lt,
    ast.GtE: operator.ge,
    ast.LtE: operator.le,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
FUNCS = {
    "tl_math.exp": np.exp,
    "tl_math.abs": np.abs,
    "libdevice.sqrt": np.sqrt,
    "libdevice.rsqrt": lambda a: 1 / np.sqrt(a),
    "triton_helpers.maximum": np.maximum,
    "triton_helpers.minimum": np.minimum,
    "tl.sigmoid": lambda a: 1 / (1 + np.exp(-a)),
    "tl.where": np.where,
}
PROLOGUE = """xoffset = tl.program_id(0) * XBLOCK
xindex = xoffset + tl.arange(0, XBLOCK)[:]
xmask = xindex < xnumel"""


def require(valid):
    if not valid:
        raise ValueError("Outside the pointwise launch contract")


def parse(r):
    tree = ast.parse(r["src"])
    require(len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef))
    fn = tree.body[0]
    require(fn.name == r["name"] and re.fullmatch(r"triton_poi_\w+", fn.name))
    pointers = [x.arg for x in fn.args.args[:-2]]
    require(1 <= len(pointers) <= 12 and len(set(pointers)) == len(pointers))
    require(all(re.fullmatch(r"(?:in_out|in|out)_ptr\d+", k) for k in pointers))
    require(
        r["src"].splitlines()[0:2]
        == [
            "@triton.jit",
            f"def {fn.name}({', '.join(pointers)}, xnumel, XBLOCK : tl.constexpr):",
        ]
    )
    require(1 <= r["n"] <= 65536)
    require(
        "\n".join(ast.unparse(j) for j in fn.body[:4])
        == f"xnumel = {r['n']}\n" + PROLOGUE
    )
    return pointers, fn.body[4:]


def inputs(sizes, seed, interval=(0.25, 0.875)):
    rng = np.random.default_rng(seed)
    result = {
        k: (
            np.full(n, -7.25, dtype=np.float32)
            if k.startswith("out")
            else rng.uniform(*(interval or (0.25, 0.875)), n).astype(np.float32)
        )
        for k, n in sizes.items()
    }
    if interval is None:
        for key, buf in result.items():
            if not key.startswith("out"):
                buf[::2] *= -1
    return result


def execute(r, seed=None, interval=(0.25, 0.875)):
    names, statements = parse(r)
    x = np.arange(r["n"], dtype=np.int64)
    env = dict(xindex=x)
    sizes = dict.fromkeys(names, 0)
    stored = set()
    mem = inputs(r["sizes"], seed, interval) if seed is not None else None

    def value(a, idx=False):
        if isinstance(a, ast.Name):
            require(a.id in env and (not idx or a.id.startswith("x")))
            return env[a.id]
        if isinstance(a, ast.Constant):
            require(
                type(a.value) in ([int] if idx else [float, int])
                and abs(a.value) < 2**28
            )
            return a.value
        if isinstance(a, ast.UnaryOp) and isinstance(a.op, ast.USub):
            return -value(a.operand, idx)
        if isinstance(a, ast.BinOp) and type(a.op) in BIN:
            require(not idx or type(a.op) is not ast.Div)
            lhs, rhs = value(a.left, idx), value(a.right, idx)
            if idx:
                require(
                    type(a.op) not in (ast.FloorDiv, ast.Mod)
                    or (np.all(lhs >= 0) and np.all(rhs > 0))
                )
            else:
                require(type(a.op) not in (ast.FloorDiv, ast.Mod))
            z = BIN[type(a.op)](lhs, rhs)
            if idx:
                require(np.all(np.abs(z) < 2**30))
            return z
        require(not idx)
        if isinstance(a, ast.Compare) and len(a.ops) == 1 and type(a.ops[0]) in CMP:
            return CMP[type(a.ops[0])](value(a.left), value(a.comparators[0]))
        if isinstance(a, ast.Call):
            fn = ast.unparse(a.func)
            if fn == "tl.load":
                k, j = address(a, False)
                return mem[k][j].astype(np.float64) if mem is not None else 1.0
            if fn in FUNCS and not a.keywords:
                return FUNCS[fn](*map(value, a.args))
        raise ValueError("Unsupported expression")

    def address(call, write):
        require(
            len(call.args) == (3 if write else 2)
            and ast.unparse(call.args[-1]) == "xmask"
        )
        require(
            not call.keywords
            or (
                not write
                and len(call.keywords) == 1
                and ast.unparse(call.keywords[0])
                in ("eviction_policy='evict_first'", "eviction_policy='evict_last'")
            )
        )
        p = call.args[0]
        require(
            isinstance(p, ast.BinOp)
            and isinstance(p.op, ast.Add)
            and isinstance(p.left, ast.Name)
        )
        k = p.left.id
        require(k in sizes and k not in stored)
        j = np.broadcast_to(value(p.right, True), x.shape)
        require(j.min() >= 0 and j.max() < 524288)
        if k.startswith("in_out"):
            require(np.array_equal(j, x))
        if write:
            require("out" in k and np.array_equal(j, x))
            stored.add(k)
        else:
            require(k.startswith("in"))
        sizes[k] = max(sizes[k], int(j.max()) + 1)
        return k, j

    with np.errstate(all="ignore"):
        for st in statements:
            if isinstance(st, ast.Assign):
                require(len(st.targets) == 1 and isinstance(st.targets[0], ast.Name))
                k = st.targets[0].id
                require(re.fullmatch(r"(?:x|tmp)\d+", k) and k not in env)
                env[k] = value(st.value, k.startswith("x"))
            else:
                require(
                    isinstance(st, ast.Expr)
                    and isinstance(st.value, ast.Call)
                    and ast.unparse(st.value.func) == "tl.store"
                )
                k, j = address(st.value, True)
                y = value(st.value.args[1])
                if mem is not None:
                    require(np.isfinite(y).all() and np.max(np.abs(y)) < 1e8)
                    mem[k][j] = y
    require(
        all(sizes.values())
        and stored
        and stored == {k for k in names if "out" in k}
        and sum(sizes.values()) < 1048576
    )
    if mem is None:
        return sizes
    require(r["sizes"] == sizes)
    return mem


D = Path(".cache/rtx/fresh")
B = Path(__file__).parent
LOCK = "78c9cdd81b08744097462b1dabe29353bc10a1aadb3ee36c4df32c187cf56f2c"


NAME = "lock"
if os.environ.get("METALPORT_HOLDOUT") == "1":
    D = D / "holdout"
    NAME = "holdout"
    LOCK = "fdfa64ab57674527a80dfdaf3b4f0381b2b75336b928453b33c8bcc794ad0af0"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def rows():
    payload = (B / (NAME + ".json")).read_bytes()
    require(digest(payload) == LOCK)
    panel = json.loads((D / "panel.json").read_bytes())
    for r, meta in zip(panel, json.loads(payload), strict=True):
        require(
            digest(r["src"].encode()) == meta["digest"]
            and {k: v for k, v in r.items() if k != "src"} == meta
        )
    return panel
