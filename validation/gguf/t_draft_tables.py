"""Tables from dumped logs. usage: python -m validation.gguf.t_draft_tables RUN.log..."""
import json
import sys
from pathlib import Path

from .t_draft_report import summary

ROOT = Path(__file__).resolve().parents[2]


def load(paths):
    data = {}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if line.startswith("DATA "):
                name, value = json.loads(line[5:])
                data[name] = value
    return data


def cases(data):
    """label -> (tokens, native MTP chains, replay row)"""
    out = {}
    for name, row in data.items():
        if not name.startswith("t-draft-replay-exactStack-"):
            continue
        label = row["label"]
        if label in ("16", "32"):
            ref = json.loads((ROOT / f".cache/m5max/results/draftTrace-{label}.json").read_text())
        else:
            ref = data["t-draft-question-" + label]
        # MTP stops after an end token. Pad so every chain has seven entries.
        mtp = [t["chain"] + [-1] * (7 - len(t["chain"])) for t in ref["trace"]]
        out[label] = ref["tokens"], mtp, row
    return out


def main():
    for label, (tokens, mtp, row) in cases(load(sys.argv[1:])).items():
        print(f"\n{label}: output {len(tokens)}, target agrees {row['target_agrees']}")
        for name, chains in [("MTP", mtp), *row["chains"].items()]:
            line = [f"{summary(chains, tokens, d)['tokens_per_step']:.2f}" for d in range(3, 8)]
            print(f"  {name:10s} depth 3..7:", *line)
        for name, chains in (("MTP", mtp), ("window", row["chains"]["window"])):
            for d in range(3, 8):
                s = summary(chains, tokens, d)
                print(f"  {name} depth {d}: steps {s['steps']} drafted {s['drafted']} accepted {s['accepted']} spread {s['spread']}")
        print("  inject", row["inject_ms"], "\n  draft/feed ms", {d: (round(t["draft_ms"], 2), round(t["feed_ms"], 2), t["differs_from_full_block"]) for d, t in row["timing"].items()})


if __name__ == "__main__":
    main()
