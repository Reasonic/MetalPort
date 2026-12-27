"""Measure incremental replay savings against compact expert inputs.

The control here is proofCompactInput. A worker with a fixed longGateLaunch
reference cannot measure that incremental effect. Keep the audit untimed.
"""
from collections import Counter

from . import build_compact_input as compact
from . import build_prepared_audit as audit
from . import build_replay_fold as replay
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_short_q6 import HASHES

MODES = ("control", "compactReplay", "compactReplayAudit")


def _copy_op(host):
    start = host.index("int ggml_metal_op_cpy(")
    return host[start:host.index("\n}", start) + 2]


def compose(base, prepared, folded):
    """Only move the replay copy function and disjoint fusion and SSM sources."""
    if base.keys() != prepared.keys() or base.keys() != folded.keys():
        raise ValueError("Source sets differ")
    files = {replay.HEADER, replay.TABLE, replay.SSM}
    if {k for k in folded if folded[k] != base[k]} != files | {HOST}:
        raise ValueError("Unexpected replay source change")
    if {k for k in prepared if prepared[k] != base[k]} != {compact.MATMUL, HOST}:
        raise ValueError("Unexpected compact source change")
    before, after = _copy_op(base[HOST]), _copy_op(folded[HOST])
    if replace_once(folded[HOST], after, before) != base[HOST] or before == after:
        raise ValueError("Replay host changes escaped copy function")
    if _copy_op(prepared[HOST]) != before:
        raise ValueError("Compact path also changed copy function")
    result = dict(prepared)
    result.update({k: folded[k] for k in files})
    result[HOST] = replace_once(prepared[HOST], before, after)
    return result


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "control":
        return compact.patch_sources(raw, "proofCompactInput")
    tracing = mode == "compactReplayAudit"
    prepared = (audit.patch_sources(raw, "auditPrepared") if tracing
                else compact.patch_sources(raw, "proofCompactInput"))
    folded = replay.patch_sources(raw, "replayFoldAudit" if tracing else "replayFold")
    return compose(replay.patch_sources(raw, "control"), prepared, folded)


def coverage(lines, *, verify_tokens):
    """Require actual preparation and a replay hit at the requested width."""
    if type(verify_tokens) is not int or not 2 <= verify_tokens <= 8:
        raise ValueError("Invalid verification width")
    prefix = "MPTRACE REPLAYFOLD "
    counts = Counter()
    expert_lines = []
    for line in lines:
        if line.startswith(audit.PREFIX):
            expert_lines.append(line)
        elif line.startswith(prefix):
            channels, tokens, history = map(int, line[len(prefix):].split())
            if not 0 < channels < 2**31 or not 2 <= tokens <= 8 or history not in (0, 3, tokens+3):
                raise ValueError("Unexpected replay dispatch")
            counts[channels, tokens, history] += 1
    experts = audit.summary(expert_lines)
    if not any(row["prepared"] for row in experts):
        raise ValueError("All compact inputs used fallback")
    hits = sum(n for (_, tokens, _), n in counts.items() if tokens == verify_tokens)
    if not hits:
        raise ValueError("No replay at requested verification width")
    return {
        "experts": experts,
        "verification_hits": hits,
        "replay": [
            dict(channels=c, tokens=t, history=h, dispatches=n)
            for (c, t, h), n in sorted(counts.items())
        ],
    }


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
