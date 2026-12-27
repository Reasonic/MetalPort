"""Incremental verification and prompt changes with no permanent weight copies."""
from .build_shared_projection import HASHES
from .build_moe import build_variants
from . import build_q6_halves, build_attention_pipeline, build_q5_lanes, build_shared_projection
from .build_engine import shared_sources, combined_projection_sources

MODES=("control","paired56","paired568","paired568v","combined6","combined6v")
def patch_sources(raw,mode):
    if mode not in MODES:raise ValueError(mode)
    if mode=="control":return shared_sources(raw,"q5four")
    if mode.startswith("combined"):
        src=combined_projection_sources(raw,"combined-projections")
    else:
        src=build_shared_projection.patch_sources(raw,"twin2") if "8" in mode else shared_sources(raw,"q5four")
        build_q5_lanes.apply(src,"reorder4")
    build_q6_halves.apply(src,"halves2x4")
    if mode.endswith("v"):build_attention_pipeline.apply(src,"valuequad")
    return src
if __name__=="__main__":build_variants(MODES,HASHES,patch_sources)
