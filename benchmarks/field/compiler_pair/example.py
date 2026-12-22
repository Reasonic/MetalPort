"""Small trusted Triton program for the --triton-blocks command line option."""

import torch
import triton
import triton.language as tl


@triton.jit
def squared(input_ptr, output_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(input_ptr + i, mask=i < n, other=0.0)
    tl.store(output_ptr + i, values * values, mask=i < n)


@torch.inference_mode()
def main():
    x = torch.arange(37, dtype=torch.float32, device="cuda")
    y = torch.empty_like(x)
    squared[(triton.cdiv(x.numel(), 16),)](x, y, x.numel(), 16)
    torch.testing.assert_close(y.cpu(), x.cpu().square(), rtol=0, atol=0)
    print(f"Verified {y.numel()} squares on {y.device}")


if __name__ == "__main__":
    main()
