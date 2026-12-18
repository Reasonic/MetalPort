"""Pinned, independently compiled CUDA device definitions from production .cu files."""

import json
import re
from pathlib import Path

from benchmarks.compatibility.fetch import check, download

ROOT = Path(__file__).parent
CACHE = Path(".cache/field")
LOCK = "f8fdf44928de0566996aa9d1fd12216c0e1a1cdfbdc4578ed929f3f7658e5aab"
# Keep token offsets so source slices preserve the original comments and layout.
IGNORED = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.S)
HEADER = re.compile(
    r"(?:(?P<template>template\s*<(?P<params>[^;>{}]+)>)\s*)?"
    r"(?:(?:static|inline|__forceinline__)\s+)*__global__\s+"
    r"(?:(?:static|inline|__forceinline__|__launch_bounds__\([^()]*\))\s+)*"
    r"void\s+(?P<name>[A-Za-z_]\w*)\s*\((?P<sig>[^(){};]*)\)\s*\{"
)


def clean(src):
    return IGNORED.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), src)


def definitions(src):
    stripped = clean(src)
    for match in HEADER.finditer(stripped):
        depth = 1
        for j in range(match.end(), len(stripped)):
            depth += (stripped[j] == "{") - (stripped[j] == "}")
            if depth == 0:
                break
        else:
            continue
        if "*" not in match["sig"] or j - match.start() > 16384:
            continue
        body = stripped[match.end() : j]
        if not re.search(
            r"threadIdx|blockIdx|CUDA_KERNEL_LOOP|CUDA_1D_KERNEL_LOOP", body
        ):
            continue
        if re.search(r"^\s*#\s*(?:include|import|line|error|warning)", body, re.M):
            continue
        types = []
        if match["params"]:
            for item in match["params"].split(","):
                if not re.fullmatch(r"\s*(?:typename|class)\s+\w+\s*", item):
                    break
                types.append("float")
            else:
                if len(types) <= 3:
                    yield match, src[match.start() : j + 1], types
            continue
        yield match, src[match.start() : j + 1], types


def profile(repo, fragment):
    """Minimal project ABI declarations. Never import or execute upstream host code."""
    declarations = []
    if repo == "BVLC/caffe" and "CUDA_KERNEL_LOOP" in fragment:
        declarations.append(
            "#define CUDA_KERNEL_LOOP(i,n) for(int i=blockIdx.x*blockDim.x+threadIdx.x; i<(n); i+=blockDim.x*gridDim.x)"
        )
    if repo == "kaldi-asr/kaldi":
        declarations.extend(
            [
                "typedef int32_t int32_cuda;",
                "typedef uint32_t uint32_cuda;",
                "typedef int32_t MatrixIndexT_cuda;",
                "typedef struct MatrixDim_ {int32_cuda rows,cols,stride;} MatrixDim;",
                "typedef struct Int32Pair {int32_cuda first,second;} Int32Pair;",
            ]
        )
    if repo == "microsoft/CNTK":
        declarations.extend(
            ["typedef int32_t CUDA_LONG;", "#define IDX2C(i,j,ld) (((j)*(ld))+(i))"]
        )
    return "\n".join([*declarations, fragment])


RESERVE = "b792b3a374eec4d753fcbbba0f87b0ab18fa2122a69315b8dda53b10897e7bda"


def cases(reserve=False):
    path = ROOT / ("reserve.json" if reserve else "kernels.json")
    rows = json.loads(check(path.read_bytes(), RESERVE if reserve else LOCK))
    assert len(rows) == len({r["body"] for r in rows}) == 200
    return rows


def fragment_text(row, fetch=False):
    path = CACHE / "blobs" / row["blob"]
    data = (
        download(row["url"], path, row["file"])
        if fetch
        else check(path.read_bytes(), row["file"])
    )
    text = data.decode("utf-8")
    fragment = text[row["start"] : row["end"]]
    check(fragment, row["digest"])
    return fragment


def source(row, fetch=False):
    fragment = fragment_text(row, fetch)
    program = profile(row["repo"], fragment)
    if "common_matrix" in row:
        from benchmarks.field.sparse import header, helpers

        if "tensor_ops" in row:
            program = profile(row["repo"], helpers(row["tensor_ops"], fetch) + fragment)
        program = header(row["common_matrix"], fetch) + program
    check(program, row["program"])
    return program
