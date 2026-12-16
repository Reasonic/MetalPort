# Resident inference and packed projections

These local prototypes are outside the v0.13 wheel and release. See the [local measurements](../../PERFORMANCE.md#local-optimization-experiments) and [replay instructions](bench/README.md). Run the tests from the repository root with `python -B -W error -m unittest experiments.next.test_cpu experiments.next.test_policy`. They require NumPy and never load PyTorch or MLX.

## Current scope

- [ResidentGenerator](residency.py) holds one model, one decoder and the most recent prompt embedding for a single serial caller. Use a new session when the encoder, weights, preprocessing or precision changes. Each request supplies its own generation parameters. A failed request clears the cache. Closing the session releases its references.
- [PackedProjections](projections.py) joins output rows for projections with the same input. It supports different output widths for grouped-query attention and keeps the existing affine quantization metadata. It cannot combine projections with different inputs such as the query and context of cross-attention. The CPU tests verify affine parameter layout only for the quantized case.
- [fastwan_session](fastwan.py) reuses the three-step sampler with the lightweight decoder. Each call supplies a prompt and keyword arguments for width, height, frames and seed. It returns RGB frames and cache hit flags. The original CLI remains the reference for resumable generation and encoding.
- The optional packed block computes Q, K and V together, applies the existing per-projection normalization and rotary operations, and preserves all keys and values for every query. It can delay evaluation across several chunks. The reference weights remain in memory alongside packed weights and the block keeps queries until attention consumes them. These choices can raise peak memory.

## Acceptance criteria

The NumPy block test checks chunk scheduling and projection wiring using simplified functions. It cannot verify MLX compilation, device placement, floating-point behavior on the GPU, or video fidelity. Keep the original dense path as the default.

Before enabling an optimization, check direct operator outputs and complete model outputs on held-out inputs and independent models. Compare the same decoder, prompt, seed, precision and native frame count. Check decoded pixels, composition, fine detail and motion over time. Keep results with different checkpoints, quantization, sampling or interpolation separate. A numerical tolerance alone cannot establish visual equivalence. Reject a path if quality, memory use or transfer to other supported workloads is unresolved.
