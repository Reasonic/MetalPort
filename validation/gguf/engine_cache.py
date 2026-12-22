"""Audit repeated, branched, evicted and long prefixes in one isolated worker."""

from argparse import ArgumentParser
from pathlib import Path
import json
from metalport.gguf.engine import Engine
from metalport.gguf.benchmark import digest


def measure(model, backend):
    with Engine(
        model, backend=backend, context=8192, cache_mb=256, plugin="qwen4-mtp"
    ) as engine:
        if engine.capabilities["plugin"] != "none" or engine.capabilities["mtp"]:
            raise ValueError("Use a model without the registered draft head")
        text = (
            "Translate to Italian. Here are some sample points."
            + " Triangle is a shape that has three sides." * 55
        )
        answer = engine.generate(text, max_tokens=32)
        ids = engine.last_result["input_ids"]
        if "".join(engine.stream(text, max_tokens=32)) != answer:
            raise ValueError("Streamed response differs")

        def check(prompt, hit=None, ref=None, limit=32):
            result = engine.generate_ids(prompt, max_tokens=limit, audit=True)
            s = result["stats"]
            if hit is not None and bool(s["cache_n"]) != hit:
                raise ValueError("Unexpected reuse")
            if s["cache_bytes"] > 256 << 20 or s["fresh_n"] + s["cache_n"] != len(
                prompt
            ):
                raise ValueError("Invalid cache accounting")
            if s["cache_n"] and s["prompt_tps"] is not None:
                raise ValueError("Reuse reported as fresh prefill")
            if ref and any(
                result[k] != ref[k] for k in ("scores_sha256", "tokens", "text")
            ):
                raise ValueError("Cache changed response or scores")
            return result

        times = []
        engine.reset()
        ref = check(ids, False)
        times.append(ref["stats"])
        for i in range(1, 6):
            if i % 2 == 0:
                engine.reset()
            times.append(check(ids, bool(i % 2), ref)["stats"])
        check(ids[:-9] + [10] * 9, False)
        check(ids, True, ref)
        for value in range(5):
            check(ids[:-10] + [value] * 10, False, limit=2)
        check(ids, False, ref)
        engine.reset()
        long = (ids * 20)[:4608]
        a = check(long, False, limit=16)
        b = check(long, True, a, limit=16)
        branch = long[:-2] + [8, 7]
        branched = check(branch, True, limit=16)
        engine.reset()
        check(branch, False, branched, limit=16)
        return dict(
            timings=times,
            capabilities=engine.capabilities,
            input_sha256=digest(ids),
            output_sha256=digest(ref["tokens"]),
            score_digest=ref["scores_sha256"],
            long=[a["stats"], b["stats"]],
            branch=branched["stats"],
            eviction_checked=True,
            branch_scores_sha256=branched["scores_sha256"],
            long_scores_sha256=a["scores_sha256"],
        )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("model", "backend", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = measure(args.model, args.backend)
    with args.output.open("x") as file:
        json.dump(report, file, indent=2)
