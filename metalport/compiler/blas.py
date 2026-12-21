"""Checked column-major SGEMM replacement for C++ extension host calls."""

import math

import torch

from ..runtime import record
from .ir import require

ABI = """
struct mp_blas_handle;
using cublasHandle_t = mp_blas_handle*;
namespace at {namespace cuda { cublasHandle_t getCurrentCUDABlasHandle(); }}
enum cublasOperation_t {CUBLAS_OP_N=0,CUBLAS_OP_T=1};
int cublasSgemm(cublasHandle_t,cublasOperation_t,cublasOperation_t,int,int,int,
                const float*,const float*,int,const float*,int,const float*,float*,int);
"""


def translate(args, expr, ref, children, typ):
    require(len(args) == 14)

    def scalar(x):
        while x["kind"] == "ImplicitCastExpr" and x["castKind"] == "NoOp":
            (x,) = children(x)
        require(
            x["kind"] == "UnaryOperator"
            and x["opcode"] == "&"
            and typ(x) in ("float *", "const float *")
            and ref(x)["kind"] in ("VarDecl", "ParmVarDecl"),
            "Expected host FP32 scalar address",
        )
        return ("get", ref(x)["id"])

    return (
        "sgemm",
        *(scalar(x) if i in (6, 11) else expr(x) for i, x in enumerate(args)),
    )


HANDLE = object()


def sgemm(ready, owned, handle, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc):
    require(handle is HANDLE and not torch.is_autocast_enabled("mps"))
    require(all(type(v) is int and v in (0, 1) for v in (ta, tb)))
    require(all(type(v) is int and 0 < v < 2**31 for v in (m, n, k, lda, ldb, ldc)))
    require(
        all(type(v) is float and math.isfinite(v) for v in (alpha, beta))
        and alpha != 0.0
    )
    require(
        all(
            type(t) is torch.Tensor
            and t.is_mps
            and t.is_contiguous()
            and t.dtype == torch.float32
            for t in (a, b, c)
        )
    )
    require(
        a in ready
        and b in ready
        and c in owned
        and c.untyped_storage().data_ptr()
        not in (a.untyped_storage().data_ptr(), b.untyped_storage().data_ptr()),
        "Expected distinct owned SGEMM output",
    )
    require(
        c in ready or (beta == 0.0 and ldc == m and c.numel() == m * n),
        "SGEMM reads or leaves uninitialized storage",
    )

    def matrix(t, r, s, ld, trans=0):
        rows, cols = (s, r) if trans else (r, s)
        require(
            ld >= rows and (cols - 1) * ld + rows <= t.numel(),
            "Invalid BLAS leading dimension or storage",
        )
        raw = torch.as_strided(t, (rows, cols), (1, ld))
        return raw.T if trans else raw

    x = matrix(a, m, k, lda, ta)
    y = matrix(b, k, n, ldb, tb)
    out = matrix(c, m, n, ldc)
    result = torch.mm(x, y) * alpha
    if beta != 0.0:
        result = result + out * beta
    out.copy_(result)
    ready.add(c)
    record("compiler/sgemm_mps")
    return 0
