**metalport-community-v1 · Apple M5 · 10 GPU cores · 32 GiB**
MPS · macOS 26.6.2 · PyTorch 2.9.1 · MetalPort 0.33.0 (e5853082ea)

Tiled attention setting · auto

FP32 synthetic inference · median ms over 21 calls · lower is better

| Workload | Native PyTorch | MetalPort |
| --- | ---: | ---: |
| Vision · residual convolutions | 1.393 | 1.415 |
| Transformer · feed-forward | 3.879 | 3.884 |
| Dense attention · 1024 tokens | 2.738 | 1.564 |

FP16 grouped attention · median ms over 21 calls · lower is better

| Workload | Native PyTorch | MetalPort |
| --- | ---: | ---: |
| GQA · 1 × 4096 · 16/4 heads · dim 64 | 1.386 | 0.269 |
| GQA · 4 × 4096 · 16/4 heads · dim 64 | 1.453 | 0.418 |
| GQA · 1 × 8192 · 32/4 heads · dim 128 | 8.638 | 0.550 |

FastWan · 81 frames at 480p · 90.10 s total · 73.89 s denoising
MLX 0.32.5 · fused rotary True · runner cdd06356ac · MP4 9328b29f24
