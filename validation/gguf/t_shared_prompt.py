"""Does reusing the shared beginning of a prompt keep every score bit on this model and chip? Needs the GPU and exact libraries.

python t_shared_prompt.py MODEL.gguf OUT.jsonl WORKER_DIR... [--cases 200:142,561:142] [--new 16] [--context 4096] [--rounded]

WORKER_DIR has metalport-engine and its libraries. A case is TOKENS:BEGINNING. Each one runs the prompt in one piece (unsplit), with a stop after the
beginning (split), and restored after another prompt with the same beginning. Good: the three score digests are equal, or in fast mode the tokens.
The default cases also leave 17 to 35 tokens after the stop. Exact mode does not stop there, so --rounded shows them, to find the smallest safe rest.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess

WORDS = "The harbour master wrote down every ship, its cargo, the weather and the name of the captain before noon. ".split()


class Worker:
    def __init__(self, folder, args):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("MP_", "LLAMA_", "GGML_"))}
        self.args = args
        self.p = subprocess.Popen([Path(folder) / "metalport-engine", args.model, str(args.context), "3", "none"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, env=env)
        self.p.stdout.readline()

    def send(self, request):
        self.p.stdin.write(json.dumps(request).encode() + b"\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline() or "{}")

    def __call__(self, **request):
        r = self.send(dict(max_tokens=self.args.new, predictor="direct", stop_eos=False, audit=True, rounded=self.args.rounded, **request))
        if "tokens" not in r:
            raise SystemExit(f"worker: {r or 'ended'}")
        return r

    def close(self):
        self.p.stdin.close()
        self.p.wait(60)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("out", type=Path)
    p.add_argument("workers", nargs="+")
    p.add_argument("--cases", default="200:142,561:142,561:100,180:110,900:142," + ",".join(f"200:{196 - r}" for r in (17, 18, 19, 20, 24, 31)))
    p.add_argument("--new", type=int, default=16)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--rounded", action="store_true")
    args = p.parse_args()
    cases = [tuple(map(int, c.split(":"))) for c in args.cases.split(",")]
    longest = max(n for n, _ in cases)
    text = " ".join(WORDS[(7 * i * i + i) % len(WORDS)] for i in range(longest + 100))       # every word is at least one token
    bad = 0
    for folder in args.workers:
        w = Worker(folder, args)
        ids = w(messages=[dict(role="user", content=text)])["input_ids"]
        for n, k in cases:
            prompt, other, share = ids[:n], ids[:k] + ids[k + 9:k + 9 + min(n - k, 60)], dict(opening=k, shared_mb=64)
            w.send({"reset": True})
            runs = [w(ids=prompt), w(ids=prompt, **share)]
            w.send({"reset": True})
            w(ids=other, **share)
            runs.append(w(ids=prompt, **share))
            digests, stats = [r["scores_sha256"][:12] for r in runs], runs[2]["stats"]
            row = dict(worker=folder, tokens_n=n, beginning=k, stop=stats["opening_n"], cache_n=stats["cache_n"], digests=digests, tokens_equal=runs[0]["tokens"] == runs[1]["tokens"] == runs[2]["tokens"],
                       prompt_ms=[round(r["stats"]["prompt_ms"], 1) for r in runs], bytes=stats["shared_bytes"])
            with args.out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            good = row["tokens_equal"] and (args.rounded or len(set(digests)) == 1)
            bad += not good
            print(f"{Path(folder).name:8} {n:5} tokens, stop {stats['opening_n']:4}, restored {stats['cache_n']:4}: split {'equal' if digests[1] == digests[0] else 'other'} scores, restored "
                  f"{'equal' if digests[2] == digests[0] else 'other'} scores, tokens {'equal' if row['tokens_equal'] else 'DIFFERENT'}, prompt {row['prompt_ms']} ms", flush=True)
        w.close()
    raise SystemExit(bool(bad))


if __name__ == "__main__":
    main()
