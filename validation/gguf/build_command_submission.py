"""Compare alternative command-buffer boundaries on the single-encoder Metal path."""
from .build_prefill import CONTEXT
from .build_short_q6 import HASHES
from .build_moe import replace_once,build_variants

MODES=("control","earlycommit","fewercommits","skipwalk","serialencoder","adaptivechunks")
def apply(src,mode):
    if mode not in MODES:raise ValueError(mode)
    if mode=="control":return src
    c=src[CONTEXT]
    if mode=="skipwalk":
        # cb_start is consumed only on the legacy path. Capture decrements
        # the countdown after this branch, so leave all capture states alone.
        marker="""        {
            const int n_rest   = gf->n_nodes - MIN(n_main, gf->n_nodes);"""
        c=replace_once(c,marker,"""        if (n_cb!=1 || ctx->abort_callback!=NULL || ctx->capture_compute>=0) {
            const int n_rest   = gf->n_nodes - MIN(n_main, gf->n_nodes);""")
    elif mode=="serialencoder":
        c=replace_once(c,"ctx->use_concurrency, false, ctx->debug_graph);","false, false, ctx->debug_graph);")
    else:
        c=replace_once(c,"            const int n_nodes_chunk = 256;","")
        marker="            for (int i0 = 0; i0 < gf->n_nodes; ) {"
        schedule={
          "earlycommit":"i0==0 ? 48 : 256",
          "fewercommits":"i0==0 ? 256 : 1024",
          "adaptivechunks":"i0==0 ? 48 : (i0<512 ? 256 : 1024)",
        }[mode]
        c=replace_once(c,marker,marker+"\n                const int n_nodes_chunk = "+schedule+";")
    src[CONTEXT]=c
    return src
def patch_sources(raw,mode):
    from .build_engine import shared_sources
    return apply(shared_sources(raw,"q5four"),mode)
if __name__=="__main__":build_variants(MODES,HASHES,patch_sources)
