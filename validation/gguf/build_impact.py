"""One change at a time on top of a measured two-row expert and Q6 build."""

from importlib import import_module

from . import build_component_trace, build_neighbor_plan
from .build_moe import build_variants
from .build_short_q6 import HASHES

BASE = "neighborPlan2"
# Names include the baseline generation so measurements remain reproducible.
FAMILIES = {
    "q5_lanes": ("quad2", "reorder2", "quad4", "sibling2", "pair4"),
    "projection_fan": ("fan128", "fan256", "fanbank"),
    "q5_tiles": ("band128", "stride96", "edge64"),
    "q8_stripes": ("stripeload", "stripesimd", "stripe2"),
    "attention_pipeline": ("keypair", "keyquad", "valuepair", "headpair", "headquad"),
    "delta_broadcast": ("pipelinedgate", "parallelrows", "values32", "gates32"),
    "command_submission": ("earlycommit", "adaptivechunks", "fewercommits", "skipwalk"),
    "gate_tiles": ("k128", "k64", "k64double"),
}
VARIANTS = {"np2" + name: (module, name)
            for module, options in FAMILIES.items() for name in options}
MODES = ("control", "traceNP2", *VARIANTS)


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_neighbor_plan.patch_sources(raw, BASE)
    if mode == "control":
        return src
    if mode == "traceNP2":
        return build_component_trace.instrument(src)
    module, variant = VARIANTS[mode]
    return import_module(".build_" + module, __package__).apply(src, variant)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
