"""cycle's chained worker with expert's larger prompt pieces (safe4). Nothing else changes.

chainsafe: build_t_cycle_worker's chainpick + safe4. longsafe: its chainlong + safe4.
Needs a Metal library that carries build_t_cycle_chain, and T_CYCLE=drp to select the parts.
"""
from . import build_draft_gate as gate
from . import build_t_cycle_worker as cycle
from . import build_t_expert_worker as expert

MODES = {"chainsafe": "chainpick", "longsafe": "chainlong"}


def sources(mode):
    if mode not in MODES:
        raise ValueError(mode)
    return expert.patch(*cycle.sources(MODES[mode]), "safe4")


def build(source, control, dest, mode):
    text, keep = sources(mode), gate.sources
    gate.sources = lambda _: text   # same compile and manifest steps
    try:
        gate.build(source, control, dest, mode)
    finally:
        gate.sources = keep
