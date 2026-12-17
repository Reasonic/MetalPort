"""Specialize Clang device functions with launch-time scalars and optional buffers."""

from functools import lru_cache
import re

from ..runtime import Unsupported
from .ir import lower, require


def nullable(text, name):
    match = re.search(
        r"^define [^\n]*ptx_kernel void @" + re.escape(name) + r"\(", text, re.M
    )
    if not match:
        return False
    end = text.find("\n}", match.end())
    return (
        end > 0
        and re.search(r"icmp (eq|ne) ptr %\d+, null\b", text[match.end() : end])
        is not None
    )


def specialize(text, name, values):
    import torch

    require(
        len(text) <= 2**20
        and len(values) <= 64
        and re.fullmatch(r"\w+", name, re.ASCII)
    )
    # No device objects or data enter the cache.
    signature = tuple(
        "tensor"
        if isinstance(v, torch.Tensor)
        else v
        if v is None or type(v) is int
        else "other"
        for v in values
    )
    kernel = _lower(text, name, signature)
    for v, (role, _) in zip(values, kernel.parameters, strict=True):
        require(v is not None or role == "unused", "Nullable argument still accessed")
    return kernel


@lru_cache(maxsize=16)
def _lower(text, name, signature):
    from llvmlite import binding as llvm

    # Only the numbered, single-line ABI produced by this project's Clang
    # frontend is eligible. Do not substitute values in other functions.
    match = re.search(
        r"^define [^\n]*ptx_kernel void @"
        + re.escape(name)
        + r"\(([^\n]*)\) [^\n]*\{\n",
        text,
        re.M,
    )
    require(match, "Expected a Clang CUDA kernel")
    # Clang can add attributes such as initializes((0, 4)). Only a
    # numbered SSA argument can terminate a parameter declaration.
    args = re.sub(r"( %\d+), ", r"\1\n", match[1]).splitlines()
    require(len(args) == len(signature))
    end = text.find("\n}", match.end())
    require(end > 0)
    body = text[match.end() : end]
    constants = {}
    for n, (decl, value) in enumerate(zip(args, signature)):
        require(decl.endswith(" %" + str(n)), "Expected numbered kernel arguments")
        if decl.startswith("i32 ") and type(value) is int:
            require(-(2**31) <= value < 2**31)
            constants[str(n)] = str(value)
        if decl.startswith("ptr ") and (value is None or value == "tensor"):
            body = re.sub(
                r"icmp (eq|ne) ptr %" + str(n) + r", null\b",
                r"icmp \1 i32 " + str(int(value is not None)) + ", 0",
                body,
            )
    body = re.sub(r"%(\d+)\b", lambda m: constants.get(m[1], m[0]), body)
    source = text[: match.end()] + body + text[end:]

    # Inline only non-recursive, single-use internal closure operators.
    def inline(m):
        symbol = m[2]
        if source.count("@" + symbol + "(") != 2 or not re.search(
            r"call void @" + re.escape(symbol) + r"\(", body
        ):
            return m[0]
        return m[0] + " alwaysinline"

    source = re.sub(
        r"^(define linkonce_odr [^\n]*? void @(_ZZ\w+_clEv)\([^\n]*?\) local_unnamed_addr)",
        inline,
        source,
        flags=re.M,
    )
    try:
        with (
            llvm.create_context() as ctx,
            llvm.parse_assembly(source, context=ctx) as mod,
        ):
            mod.verify()
            with (
                llvm.create_pipeline_tuning_options(speed_level=1) as tuning,
                llvm.create_pass_builder(None, tuning) as builder,
                llvm.create_new_module_pass_manager() as pm,
            ):
                pm.add_always_inliner_pass()
                pm.add_sroa_pass()
                pm.add_sccp_pass()
                pm.add_simplify_cfg_pass()
                pm.add_instruction_combine_pass()
                pm.add_aggressive_dce_pass()
                pm.run(mod, builder)
            mod.verify()
            return lower(mod.get_function(name), None)
    except (
        RuntimeError,
        ValueError,
        IndexError,
        KeyError,
        TypeError,
        OverflowError,
        NameError,
    ) as exc:
        raise Unsupported("Failed device specialization: " + str(exc)[:200]) from exc
