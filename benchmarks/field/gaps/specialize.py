"""Compare a live upstream Triton launch against frozen LLVM exports."""

import contextlib
import io
import os
import sys
from unittest.mock import patch

import torch

import metalport
from metalport.compiler import TritonKernel, export_cache, jit, use_compiler
from metalport.runtime import Unsupported

from . import ROOT, save, source


@torch.inference_mode()
def main(output):
    source("matrix_transpose.py")
    source("vector_addition.py")
    assert os.environ["METALPORT_TRITON_CACHE"]
    cmd = (sys.executable, "-m", "benchmarks.field.offline_triton")
    sys.path.insert(0, str(ROOT))
    rows = []
    with use_compiler(triton_command=cmd), metalport.enable("mps", root=ROOT) as r:
        with contextlib.redirect_stdout(io.StringIO()):
            import matrix_transpose as m
            import vector_addition as v
        assert len(m.result_gold) == 2 and len(v.result_gold) == 4
        for size in (1, 511, 1024, 1031):
            x, y = [torch.randn(size, device="mps") for _ in range(2)]
            assert torch.equal(v.add(x, y), x + y)
        for height, width, dtype in (
            (16, 16, torch.float16),
            (32, 64, torch.float16),
            (16, 16, torch.float32),
        ):
            if dtype == torch.float16:
                torch.manual_seed(123)
                got = m.wrapper(height, width)
                torch.manual_seed(123)
                ref = torch.randn((height, width), dtype=dtype, device="mps")
                assert torch.equal(got, ref.T)
            for step in (0, 3, 0):
                pitch = width + step
                src = torch.randn(height, pitch, device="mps", dtype=dtype)
                out = torch.full(
                    (width, height + step), -33.0, device="mps", dtype=dtype
                )
                expected = out.clone()
                expected[:, :height].copy_(src[:, :width].T)
                params = (pitch, 1, height + step, 1, height, width)
                before = jit._specialize.cache_info()
                with patch.object(jit, "_specialize", wraps=jit._specialize) as used:
                    m.kernel[(1,)](src, out, *params)
                _, request, location = used.call_args.args
                hit = jit._specialize.cache_info().hits > before.hits
                assert torch.equal(out, expected)
                if step:
                    assert hit
                kind = "*fp16" if dtype == torch.float16 else "*fp32"
                artifact = export_cache.read(export_cache.entry(location, request))
                assert (
                    artifact["constants"] == dict(SIZE_M=height, D_HEAD=width)
                    and artifact["args"][0][1] == kind
                )
                frozen = TritonKernel(artifact)
                out.fill_(-33.0)
                frozen[(1,)](src, out, *params)
                assert torch.equal(out, expected)
                rows.append(
                    dict(
                        shape=[height, width],
                        stride=pitch,
                        kind=kind,
                        hit=hit,
                        source=artifact["digest"],
                        exact=True,
                    )
                )
        assert len({row["source"] for row in rows}) == 1
        before = out.clone()
        for changes in [
            (src.half(), out, *params),
            (src, out, *params[:-1], width * 2),
        ]:
            try:
                frozen[(1,)](*changes)
            except Unsupported:
                pass
            else:
                raise AssertionError("Accepted stale specialization")
            assert torch.equal(out, before)
        jit._specialize.cache_clear()
        with patch.object(
            jit.subprocess, "run", side_effect=AssertionError("cache miss")
        ):
            m.kernel[(1,)](src, out, *params)
            assert torch.equal(out, before)
    save(
        output,
        rows=rows,
        calls=dict(r.counts),
        persistent_hit=True,
        stale_rejections=2,
        caller_checks=6,
    )


if __name__ == "__main__":
    main(sys.argv[1])
