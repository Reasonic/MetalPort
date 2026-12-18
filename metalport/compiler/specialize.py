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


def present(text, name):
    """Precompile the all-present variant without guessing scalar values."""
    header = re.search(r"^define [^\n]*ptx_kernel void @" + re.escape(name) +
                       r"\(([^\n]*)\) [^\n]*\{\n",text,re.M)
    require(header,"Expected a Clang CUDA kernel")
    decls=re.sub(r"( %\d+), ",r"\1\n",header[1]).splitlines()
    return _lower(text,name,tuple("tensor" if d.startswith("ptr ") else "other" for d in decls))


@lru_cache(maxsize=16)
def typed_variants(text, name):
    """Prove both sides of a single i32 zero-test select different buffer ABIs."""
    match = re.search(r"^define [^\n]*ptx_kernel void @" + re.escape(name)
                      + r"\(([^\n]*)\) [^\n]*\{\n", text, re.M)
    require(match and len(text)<=2**20, "Expected a Clang CUDA kernel")
    args = re.sub(r"( %\d+), ", r"\1\n", match[1]).splitlines()
    body = text[match.end():text.index("\n}",match.end())]
    candidates = [j for j,arg in enumerate(args) if arg.startswith("i32 ") and
                  re.search(r"icmp (eq|ne) i32 %"+str(j)+r", 0\b",body)
                  and len(re.findall("%"+str(j)+r"\b",body))==1]
    require(len(candidates)==1 and len(args)<=64, "Ambiguous buffer selector")
    index=candidates[0]
    def variant(flag):
        return _lower(text,name,tuple(flag if j==index else "other" for j in range(len(args))))
    first,second=variant(0),variant(1)
    require(any(a==b and a in ("read","write","inout") and {x,y}=={"float","half"}
                for (a,x),(b,y) in zip(first.parameters,second.parameters,strict=True)),
            "Expected an FP32/FP16 buffer selector")
    return index,first,second


def precompile(text, name):
    if nullable(text, name):
        return (present(text, name),)
    return typed_variants(text, name)[1:]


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
        else ("bool", v)
        if type(v) is bool
        else v
        if v is None or type(v) is int
        else "other"
        for v in values
    )
    try:
        kernel = _lower(text, name, signature)
    except Unsupported:
        # Folding a unit stride can make LLVM merge otherwise independent
        # writable pointers. Keep pointer presence and bool selectors fixed,
        # but let checked launch parameters supply the integer dimensions.
        # Re-run the entire verifier before dispatch. Never retry a launch.
        if not nullable(text, name) or any(
            type(v) is int and not -(2**31) <= v < 2**31 for v in signature
        ):
            raise
        dynamic = tuple("other" if type(v) is int else v for v in signature)
        if dynamic == signature:
            raise
        kernel = _lower(text, name, dynamic)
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
        if decl.startswith("i1 ") and type(value) is tuple and value[0]=="bool":
            constants[str(n)]="true" if value[1] else "false"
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
                # InstCombine can expose a constant branch whose untaken
                # edge feeds poison into a PHI. Remove unreachable edges
                # before verifying the remaining SSA values.
                pm.add_simplify_cfg_pass()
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
