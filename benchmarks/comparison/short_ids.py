"""Prepare the two Qwen4 cases from a trusted local Inferrax checkout.

No GPU use. Optionally ingest a complete fixed-ID driver's JSONL output.
"""

import argparse
import ast
import json
from pathlib import Path

from tokenizers import Tokenizer
from compare_ids import digest, summarize


def cases(checkout, tokenizer):
    source = (checkout / "benchmarks/compare.py").read_text()
    names = {"CODE_PROMPT_QWEN4": "official-code", "CHAT_PROMPT_QWEN4": "official-chat"}
    prompts = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
            if key in names:
                prompts[names[key]] = ast.literal_eval(node.value)
    tok = Tokenizer.from_file(str(tokenizer))
    trial = {}
    for name, length in [("warmup", 22), ("official-code", 41), ("official-chat", 54)]:
        if name == "warmup":
            text = (
                "<|im_start|>user\nList ten primary colors used in print and display."
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        else:
            text = (
                "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                "<|im_start|>user\n"
                + prompts[name]
                + "<|im_end|>\n<|im_start|>assistant\n<think>"
            )
        ids = tok.encode(text, add_special_tokens=False).ids
        if len(ids) != length or tok.decode(ids, False) != text:
            raise ValueError(f"Unexpected tokenizer or prompt for {name}")
        trial[name] = dict(
            ids=ids,
            text=text,
            sha256=digest(ids),
            expected=None,
            limit=12 if name == "warmup" else 128,
        )
    warm = {"warmup": trial["warmup"]}
    for name in names.values():
        for i in range(6):
            warm[name + str(i)] = trial[name]
    return trial, warm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--ingest", choices=["warmir8", "warmir12", "warmir16", "warmdirect", "warmmlx"]
    )
    args = parser.parse_args()
    trial, warm = cases(args.checkout, args.tokenizer)
    folder = args.folder
    if not args.ingest:
        folder.mkdir(parents=True, exist_ok=False)
        for filename, data in [("trial.json", trial), ("warm.json", warm)]:
            (folder / filename).write_text(json.dumps(data) + "\n")
        print(" ".join(warm))
        return
    if json.loads((folder / "warm.json").read_text()) != warm:
        parser.error("Mismatched fixtures")
    rows = [
        json.loads(line)
        for line in (folder / f"{args.ingest}.jsonl").read_text().splitlines()
    ]
    if [r["name"] for r in rows] != list(warm):
        parser.error("Incomplete or out-of-order results")
    for row in rows:
        name = row["name"]
        if row["cached"] or not row["tokens"]:
            parser.error("Cache hit or empty output")
        if name != "warmup":
            row["input_sha256"] = warm[name]["sha256"]
            (folder / f"{args.ingest}-0-{name}.json").write_text(json.dumps(row) + "\n")
    summary = summarize(folder, args.tokenizer)
    (folder / "results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
