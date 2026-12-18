"""Extract pinned KernelBook reductions without evaluating any downloaded Python."""

import ast
import json
import re
from pathlib import Path

from benchmarks.compatibility.fetch import BOOK, BOOK_SHA, check, digest, download
from benchmarks.field.corpus import CACHE, ROOT

LOCK = "e3287661455d543841b75b6c5df0f03fed383a429b3659189dedad1f63886460"

PRELUDE = """import triton
import triton.language as tl
import triton.language as tl_math
from triton.language.extra.cuda import libdevice
import triton.language as triton_helpers
"""
# Inductor's max2 reduces across an axis. Other calls use the original Triton names.
HELPERS = """from triton.language import max as max2, maximum, minimum
"""
PRELUDE = PRELUDE.replace(
    "import triton.language as triton_helpers", "import triton_helpers"
)


# The first argument indexes 32-cell axes in the 3-D pooling gather.
# Pin the caller ABI separately from the kernel text.
INDEXED = "0d5ac29dfda171ca9012dfe5223bab31ba5e4b8fa7ee4df5e41494860f9d8964"


def validate(src):
    tree = ast.parse(src)
    assert len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef)
    fn = tree.body[0]
    loop = fn.name.startswith("triton_red_")
    assert re.fullmatch("triton_(?:per|red)_[a-zA-Z0-9_]+", fn.name)
    assert [ast.unparse(d) for d in fn.decorator_list] == ["triton.jit"]
    args = [a.arg for a in fn.args.args]
    suffix = ["xnumel", "rnumel", "XBLOCK"] + (["RBLOCK"] if loop else [])
    assert args[-len(suffix) :] == suffix
    assert all(
        re.fullmatch(r"(?:in|out|in_out)_ptr\d+", a) for a in args[: -len(suffix)]
    )
    assert not fn.args.defaults and not fn.args.kw_defaults and not fn.returns
    assert ast.unparse(fn.args.args[-1].annotation) == "tl.constexpr"
    allowed = set(
        "Module FunctionDef arguments Assign AnnAssign Expr Attribute arg Name Constant BinOp Compare Subscript Call Load Store Mult Add Lt Tuple List FloorDiv keyword Div Slice Sub Mod BitAnd Gt UnaryOp GtE USub NotEq".split()
    )
    attrs = set(
        "max2 sqrt broadcast_to rsqrt sum abs log1p where program_id erf log int32 float32 pow sigmoid to full store int1 minimum exp arange debug_barrier load jit expm1 maximum nearbyint dtype constexpr".split()
    )
    if loop:
        assert ast.unparse(fn.args.args[-2].annotation) == "tl.constexpr"
        allowed.update(["For", "LtE", "Eq", "BitOr", "Invert"])
        attrs.update(["int64", "isnan", "tanh", "log2", "shape"])
    for node in ast.walk(tree):
        if isinstance(node, ast.For):
            assert (
                not node.orelse and ast.unparse(node.iter) == "range(0, rnumel, RBLOCK)"
            )
            assert ast.unparse(node.target) == "roffset"
        assert type(node).__name__ in allowed
        if isinstance(node, ast.Name):
            assert (
                re.fullmatch(
                    r"(?:[rx]|_?tmp)\d+|[xr](?:index|mask|numel)|xoffset|[XR]BLOCK|tl|tl_math|triton|triton_helpers|libdevice|float|range|roffset|rbase",
                    node.id,
                )
                or node.id in args
            )
        if isinstance(node, ast.Attribute):
            assert node.attr in attrs
        if isinstance(node, ast.keyword):
            assert node.arg in ("other", "eviction_policy")
        if isinstance(node, ast.Constant) and type(node.value) is str:
            assert (
                node.value in ("evict_last", "-inf")
                or loop
                and node.value in ("nan", "evict_first")
            )
    return args


def candidates(*, loops=False):
    import pyarrow.parquet as pq

    path = Path(".cache/conformance/book.parquet")
    if path.exists():
        check(path.read_bytes(), BOOK_SHA)
    else:
        download(BOOK, path, BOOK_SHA)
    seen = set()
    for batch in pq.ParquetFile(path).iter_batches(
        512, columns=["repo_name", "uuid", "triton_code", "synthetic", "sha"]
    ):
        for row in batch.to_pylist():
            if row["synthetic"]:
                continue
            for m in re.finditer(
                r"(?ms)^@triton\.jit\ndef (triton_(?:red|per)_\w+)\(([^)]*)\):\n((?:    [^\n]*\n)+)",
                row["triton_code"],
            ):
                name, args, body = m.groups()
                if name.startswith("triton_red_") != loops:
                    continue
                if (
                    len(body) > 3800
                    or "XBLOCK" not in args
                    or body.count("tl.store") != 1
                ):
                    continue
                if "tl.sum" not in body:
                    continue
                x = re.search(r"xnumel = (\d+)", body)
                if loops:
                    block = re.search(r"rnumel = (\d+)", body)
                    if "for roffset in range(" not in body:
                        continue
                    extent = int(x[1]) if x else 1
                else:
                    if not x or "xindex =" not in body or "rindex =" not in body:
                        continue
                    block = re.search(r"RBLOCK: tl.constexpr = (\d+)", body)
                    extent = int(x[1])
                if not block or not 0 < extent * int(block[1]) <= 2 ** (
                    22 if loops else 20
                ):
                    continue
                key = digest(re.sub(r"\s", "", body))
                if key in seen:
                    continue
                try:
                    validate(m[0])
                except (SyntaxError, AssertionError, ValueError):
                    continue
                seen.add(key)
                yield dict(
                    repo=row["repo_name"],
                    uuid=row["uuid"],
                    commit=row["sha"],
                    name=name,
                    src=m[0],
                    body=key,
                    digest=digest(PRELUDE + m[0]),
                    x=extent,
                    width=int(block[1]),
                )


LOCKS = {
    "reductions": LOCK,
    "loops": "98c5dea8168a6a0187726ef36061905119eef72a93e9af4ba5466bee8ce410ad",
    "reserve-reductions": "daeb1b6b6e87eeb63a3dfb692f33a1bcf488e0ebcdd4ad4427d0c9071c9ccae0",
}


def export_name(suite, block, warps, rblock):
    prefix = "exports" if suite == "reductions" else suite
    if suite == "loops":
        assert block == 1 and rblock in (32, 64, 128, 256)
        prefix += "-" + str(rblock)
    return CACHE / f"{prefix}-{block}-{warps}.json"


def references(suite="reductions"):
    return json.loads(check((ROOT / (suite + ".json")).read_bytes(), LOCKS[suite]))


def prepare(suite="reductions"):
    if not __debug__:
        raise ValueError("Assertions required")
    wanted = {s["body"]: s for s in references(suite)}
    found = {}
    for r in candidates(loops=suite == "loops"):
        if r["body"] in wanted:
            assert {k: v for k, v in r.items() if k != "src"} == wanted[r["body"]]
            found[r["body"]] = r
    rows = [found[k] for k in wanted]
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / (suite + ".json")).write_text(json.dumps(rows))
    print(len(rows), "verified reductions")


if __name__ == "__main__":
    for name in LOCKS:
        prepare(name)
