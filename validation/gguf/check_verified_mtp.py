"""Run a fresh b13044 MTP request against a local direct-answer fixture."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys

from metalport.gguf import backend, orders
from .verify_blocks import validate_control


def first_difference(expected, actual):
    if not expected or len(expected) != len(actual):
        raise ValueError("Different answer lengths")
    return next((i for i, (a, b) in enumerate(zip(expected, actual), 1) if a != b), 0)


def draft_trace(logs, limit, start):
    """Exclude server warmup. Require the exact requested draft prefix."""
    if logs.count("new prompt,") != 1:
        raise ValueError("Expected a single fresh request")
    request_log = logs.split("new prompt,", 1)[1]
    heads = [
        (int(a), int(b))
        for a, b in re.findall(r"MP_DRAFT_HEAD (\d+) (\d+)", request_log)
    ]
    skips = [
        (int(a), int(b))
        for a, b in re.findall(r"MP_DRAFT_SKIP (\d+) (\d+)", request_log)
    ]
    offset = 0
    for pos, count in skips:
        if pos != offset or count <= 0:
            raise ValueError("Non-contiguous draft history")
        offset += count
    if offset != start:
        raise ValueError("Draft history start not observed")
    if bool(limit) != bool(heads) or any(k != limit or n <= limit for k, n in heads):
        raise ValueError("Missing or inconsistent draft projection trace")
    timing = re.findall(
        r"statistics\s+draft-mtp:.*?dur\(b,g,a\) = [\d.]+, ([\d.]+),", request_log
    )
    return dict(
        draft_rows_requested=limit,
        draft_head_calls=len(heads),
        draft_head_shapes=sorted(set(heads)),
        draft_start=offset,
        draft_ms=float(timing[0]) if len(timing) == 1 else None,
    )


def measure(lib, model, fixture, depth, out):
    control = validate_control(fixture)
    if backend.model_hashes(model) != control["model_sha256"]:
        raise ValueError("Different weights")
    if depth not in (0, 1, 2, 3, 5):
        raise ValueError("Unsupported MTP depth")
    server = backend.check_binary(lib, stock=False)
    if backend.sha(server) != control["server_sha256"]:
        raise ValueError("Different server")
    args = argparse.Namespace(
        server=server, model=model, cpu_ple=True, context=control["context"]
    )
    n, count, *ids = map(int, (fixture / "ids.txt").read_text().split())
    limit = int(os.getenv("MP_DRAFT_ROWS", "0"))
    start = int(os.getenv("MP_DRAFT_START", "0"))
    if limit not in (0, 16384, 32768, 65536, 131072) or not 0 <= start < n:
        raise ValueError("Invalid draft experiment")
    if (limit or start) and not os.getenv("MP_TRACE_VERIFY"):
        raise ValueError("Require MP_TRACE_VERIFY for draft experiments")
    if not depth and (limit or start):
        raise ValueError("Direct control must use the complete model")
    profile = backend.PROFILE + (f"+mtp{depth}" if depth else "")
    actual = []
    log = out.with_suffix(".server.log")
    if out.exists():
        raise FileExistsError(out)
    with log.open("x") as stream, orders.server(args, profile, stream) as (request, _):

        def capture(route, body, *, read_stream):
            result = request(route, body, read_stream=read_stream)
            actual.extend(result[-1])
            return result

        sample = orders.measure(capture, ids[:n], count, speculative=bool(depth))
    if (
        bool(sample["draft_n"]) != bool(depth)
        or orders.digest(actual) != sample["tokens_sha256"]
    ):
        raise ValueError("Missing proposals or changed output digest")
    logs = log.read_text(errors="replace")
    trace = Counter(
        map(int, re.findall(r"MP_VERIFY_WIDTH (\d+)", logs.split("new prompt,")[-1]))
    )
    first = first_difference(ids[n:], actual)
    result = dict(
        input_sha256=control["input_sha256"],
        model_sha256=control["model_sha256"],
        server_sha256=control["server_sha256"],
        metal_sha256=orders.metal_hash(server),
        direct_metal_sha256=control["metal_sha256"],
        direct_tokens_sha256=control["sample"]["tokens_sha256"],
        direct_output_sha256=control["sample"]["output_sha256"],
        context=args.context,
        profile=profile,
        sample=sample,
        first_mismatch_1based=first,
        output_ids_outside_65536=sum(t >= 65536 for t in actual),
        text_exact=control["sample"]["output_sha256"] == sample["output_sha256"],
        graph_trace_requested=bool(os.getenv("MP_TRACE_VERIFY")),
        graph_widths=dict(trace),
        **draft_trace(logs, limit, start),
        common_sha256=backend.sha(lib / "libllama-common.1.dylib"),
        llama_sha256=backend.sha(lib / "libllama.1.dylib"),
    )
    if sys.platform == "darwin":
        # One server child per CLI invocation. This includes model loading
        # and mapped pages. It does not measure Metal allocations separately.
        import resource

        result["child_peak_rss_bytes"] = resource.getrusage(
            resource.RUSAGE_CHILDREN
        ).ru_maxrss
    result["buffer_size_warning"] = "does not match expectation of" in logs
    with out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if result["graph_trace_requested"] and bool(depth) != bool(trace):
        raise RuntimeError("Unexpected multi-output graph trace")
    if first or not result["text_exact"]:
        raise ValueError(f"Changed answer, first differing token {first}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("lib", "model", "fixture", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--depth", type=int, default=3)
    print(measure(**vars(parser.parse_args())))
