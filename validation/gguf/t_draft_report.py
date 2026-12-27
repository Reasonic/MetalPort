"""Accepted length per step from recorded proposals. Every reported chain is replayed greedily from the reference."""
from collections import Counter


def walk(chains, tokens, depth):
    """chains[i] proposes the tokens after tokens[i]. Returns accepted counts per step."""
    i, last, kept = 0, len(tokens) - 1, []
    while i < last:
        room = min(depth, last - i - 1)     # same budget as the engine: one token always comes from the target
        guess = chains[i][:room]
        a = 0
        while a < len(guess) and guess[a] == tokens[i + 1 + a]:
            a += 1
        kept.append((a, len(guess)))
        i += a + 1
    return kept


def summary(chains, tokens, depth):
    kept = walk(chains, tokens, depth)
    steps = len(kept)
    return dict(steps=steps, tokens_per_step=(len(tokens) - 1) / steps, drafted=sum(k for _, k in kept),
                accepted=sum(a for a, _ in kept), spread=dict(sorted(Counter(a for a, _ in kept).items())))


def every_position(chains, tokens, depth):
    """Mean tokens per step if a step started at each position (not weighted towards hard places)."""
    n = len(tokens) - 1 - depth
    total = 0
    for i in range(n):
        a = 0
        while a < depth and chains[i][a] == tokens[i + 1 + a]:
            a += 1
        total += a + 1
    return total / max(n, 1)
