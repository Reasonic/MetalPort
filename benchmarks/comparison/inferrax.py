"""CPU-only preflight for matched Inferrax / MetalPort completion requests.

Accept only trusted local fixtures. The output contains the original prompts and
answer keys. Keep it local. This command never starts a server or sends data.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer


def digest(data):
    return hashlib.sha256(data).hexdigest()


def ids_hash(ids):
    return digest(json.dumps(ids, separators=(",", ":")).encode())


def build(root, cases):
    config = json.loads((root / "config.json").read_bytes())
    index = root / "model.safetensors.index.json"
    shards = set(json.loads(index.read_bytes())["weight_map"].values())
    if not shards or any(Path(s).name != s or not s.endswith(".safetensors")
                         or not (root / s).is_file() for s in shards):
        raise ValueError("Invalid or missing MLX shards")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    bits = Counter(q["bits"] for q in config.get("quantization", {}).values()
                   if isinstance(q, dict) and "bits" in q)
    result = {
        "checkpoint": config.get("text_config", config)["model_type"],
        "shards": len(shards),
        "explicit_bits_entries": dict(bits),
        "metadata_sha256": {f: digest((root / f).read_bytes()) for f in
                            ["config.json", index.name, "tokenizer.json"]},
        "cases": {},
    }
    for name, case in cases.items():
        if ids_hash(case["ids"]) != case["sha256"]:
            raise ValueError(f"Unexpected fixture digest for {name}")
        text = case["text"]
        # Text API clients can merge tokens at truncation boundaries. Both
        # engines must use the resulting canonical sequence for this new pair.
        ids = tok.encode(text, add_special_tokens=False).ids
        if not ids or tok.decode(ids, skip_special_tokens=False) != text:
            raise ValueError(f"Lossy prompt for {name}")
        result["cases"][name] = {
            "historical_ids_match": ids == case["ids"],
            "original_sha256": case["sha256"],
            "utf8_sha256": digest(text.encode()),
            "ids_sha256": ids_hash(ids),
            "metalport_ids": ids,
            "inferrax_request": {"prompt": text, "stream": True, "temperature": 0,
                                 "max_tokens": 192},
            "expected": case.get("expected"),
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("cases", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.resolve() == args.cases.resolve() or args.output.resolve().is_relative_to(
            args.checkpoint.resolve()):
        p.error("Choose a separate output outside the checkpoint")
    plan = build(args.checkpoint, json.loads(args.cases.read_bytes()))
    args.output.write_text(json.dumps(plan, ensure_ascii=False) + "\n")
    print(plan["checkpoint"], plan["shards"], "shards", plan["explicit_bits_entries"])
    for name, row in plan["cases"].items():
        print(name, len(row["metalport_ids"]),
              "same IDs" if row["historical_ids_match"] else "rebaseline both engines")
