"""Independent one-owner in-place tuner fixture."""
import triton
import triton.language as tl


@triton.jit
def increment(X, N, T: tl.constexpr):
    index = tl.program_id(0) * T + tl.arange(0, T)
    value = tl.load(X+index, mask=index<N, other=0.)
    tl.store(X+index, value+1., mask=index<N)


if __name__=="__main__":
    import json
    from pathlib import Path
    from triton_export import export
    for width in (32,64):
        blob=export(increment,["*fp32","i32","constexpr"],dict(T=width),num_warps=width//32)
        Path(f"increment-{width}.json").write_text(json.dumps(blob))
