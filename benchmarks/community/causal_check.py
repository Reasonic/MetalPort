"""Check native MPS prefill and optionally audit real single-query decode."""

import os

LENGTHS = (128, 1024)
ISSUE = "https://github.com/Reasonic/MetalPort/issues/2"


def triangular_mask(length):
    import torch

    return torch.ones(length, length, dtype=torch.bool, device="cpu").tril().to("mps")


def measure(dtype, length, explicit):
    import torch

    mask = triangular_mask(length) if explicit else None
    q = torch.zeros(1, 1, length, 64, device="mps", dtype=dtype)
    v = torch.zeros_like(q)

    def attention():
        return torch.nn.functional.scaled_dot_product_attention(
            q, q, v, attn_mask=mask, is_causal=not explicit
        )

    before = attention()[0, 0, 0, 0].item()
    v[:, :, 1, :] = 1
    out = attention()
    # Query 0 cannot see V[1]. Query 1 sees two equally weighted values.
    return dict(
        length=length,
        before=before,
        after=out[0, 0, 0, 0].item(),
        visible=out[0, 0, 1, 0].item(),
    )


def passed(row):
    return row["before"] == 0 and row["after"] == 0 and row["visible"] == 0.5


def validate(report, dtype):
    """Validate saved measurements offline, including the positive control."""
    if (
        not isinstance(report, dict)
        or not isinstance(report.get("chip"), str)
        or not isinstance(report.get("torch"), str)
        or report["dtype"] != dtype
        or type(report["explicit"]) is not bool
        or [r["length"] for r in report["cases"]] != list(LENGTHS)
    ):
        raise ValueError("Incomplete or mismatched causal prefill check")
    for case in report["cases"]:
        if not passed(case):
            mode = "explicit mask" if report["explicit"] else "implicit causality"
            hint = (
                ""
                if report["explicit"]
                else " For the Qwen test, try generate.py source --explicit-prefill."
            )
            raise ValueError(
                f"Native MPS causal check failed on {report['chip']} with PyTorch "
                f"{report['torch']} ({dtype}, {case['length']} tokens, {mode}). "
                f"First output {case['before']} -> {case['after']}, expected 0 -> 0. "
                f"Second output {case['visible']}, expected 0.5. "
                f"Do not compare decode timings.{hint} See {ISSUE}"
            )


def probe(dtype, explicit=False):
    import torch

    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise ValueError("Start Python with PYTORCH_ENABLE_MPS_FALLBACK=0")
    if not torch.backends.mps.is_available():
        raise ValueError("The causal attention check requires MPS")
    return dict(
        chip=torch.backends.mps.get_name(),
        torch=str(torch.__version__),
        dtype=str(dtype),
        explicit=explicit,
        cases=[measure(dtype, length, explicit) for length in LENGTHS],
    )


def main():
    import argparse
    import json

    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", help="Local Qwen3-VL directory with weights, tokenizer and README.md"
    )
    parser.add_argument(
        "--chars", type=int, default=6000, help="Characters from the model card"
    )
    parser.add_argument(
        "--metalport",
        action="store_true",
        help="Audit MetalPort attention instead of native decode. Requires --model.",
    )
    args = parser.parse_args()
    if args.metalport and not args.model:
        parser.error("--metalport requires --model")

    failures = []
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for explicit in (False, True):
            report = probe(dtype, explicit)
            if dtype == torch.float16 and not explicit:
                print(f"{report['chip']} · PyTorch {report['torch']}")
            for row in report["cases"]:
                print(
                    "PASS" if passed(row) else "FAIL",
                    dtype,
                    row["length"],
                    "explicit" if explicit else "implicit",
                    f"first {row['before']} -> {row['after']}, second {row['visible']}",
                )
            try:
                validate(report, str(dtype))
            except ValueError as exc:
                failures.append(str(exc))
    if args.model:
        if __package__:
            from . import decode_check
        else:
            import decode_check
        report = decode_check.probe_model(
            args.model, args.chars, use_metalport=args.metalport
        )
        print(json.dumps(report, allow_nan=False))
        if (
            args.metalport
            and report["routes"].get("attention/dense_gqa_metal") != report["calls"]
        ):
            raise ValueError("Expected MetalPort dense GQA for every decode call")
        decode_check.validate(report, report["expected"])
    else:
        print(
            "Prefill only. Single-query decode is untested. Use --model for issue #6."
        )
    if failures:
        raise ValueError("\n".join(failures))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
