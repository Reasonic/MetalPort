"""Replay a causal request-local suffix predictor on direct answer IDs.

The direct stream is available only to the scorer. No model execution, target
quality claim or wall time estimate is implied by this offline coverage test.
"""

import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path
from .verify_blocks import validate_control


class SuffixHistory:
    """Index prior appearances of the last two IDs within this request."""

    def __init__(self, prefix, candidates=16):
        self.tokens = []
        self.ends = defaultdict(lambda: deque(maxlen=candidates))
        for token in prefix:
            self.commit(token)

    def commit(self, token):
        self.tokens.append(token)
        if len(self.tokens) >= 2:
            self.ends[tuple(self.tokens[-2:])].append(len(self.tokens))

    def propose(self, minimum, limit):
        if not 2 <= minimum <= 32 or not 1 <= limit <= 7:
            raise ValueError("Invalid suffix or proposal length")
        seq = self.tokens
        if len(seq) < minimum:
            return []
        best = minimum - 1
        result = []
        for end in reversed(self.ends.get(tuple(seq[-2:]), ())):
            if end == len(seq):
                continue
            length = 2
            while length < min(end, 32) and seq[end - length - 1] == seq[-length - 1]:
                length += 1
            if length > best:
                best = length
                result = seq[end : end + limit]
        return result


def replay(prompt, answer, minimum, width):
    if len(answer) < 2 or not 2 <= width <= 8:
        raise ValueError("Need a direct answer and a valid width")
    history = SuffixHistory(prompt)
    history.commit(answer[0])
    pos = 1
    proposed = accepted = 0
    lengths = Counter()
    hits = Counter()
    while pos < len(answer):
        # Reserve one target prediction even when all proposals match.
        capacity = min(width - 1, len(answer) - pos - 1)
        guesses = history.propose(minimum, capacity) if capacity else []
        n = 0
        for guess in guesses:
            if guess != answer[pos + n]:
                break
            n += 1
        lengths[len(guesses) + 1] += 1
        hits[n] += 1
        proposed += len(guesses)
        accepted += n
        for token in answer[pos : pos + n + 1]:
            history.commit(token)
        pos += n + 1
    cycles = sum(lengths.values())
    if accepted + cycles != len(answer) - 1 or history.tokens != prompt + answer:
        raise ValueError("Invalid verifier accounting")
    return dict(
        minimum=minimum,
        width=width,
        proposed=proposed,
        accepted=accepted,
        cycles=cycles,
        verified_widths=dict(sorted(lengths.items())),
        accepted_histogram=dict(sorted(hits.items())),
        committed_per_cycle=(len(answer) - 1) / cycles,
    )


def screen(directory):
    control = validate_control(directory)
    n, count, *ids = map(int, (directory / "ids.txt").read_text().split())
    return dict(
        input_sha256=control["input_sha256"],
        output_ids_sha256=control["sample"]["tokens_sha256"],
        length=n,
        answer_length=count,
        results=[
            replay(ids[:n], ids[n:], minimum, width)
            for minimum in (2, 3, 4, 6, 8)
            for width in (4, 6, 8)
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("fixtures", nargs="+", type=Path)
    args = parser.parse_args()
    data = dict(
        protocol="Offline causal lookup. One mandatory target token per cycle. No timing or model accuracy claim.",
        trials=[screen(d) for d in args.fixtures],
    )
    with args.out.open("x") as dest:
        json.dump(data, dest, allow_nan=False, indent=2)
        dest.write("\n")
