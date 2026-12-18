**metalport-community-v1 · Apple M5 · 10 GPU cores · 32 GiB**
MPS · macOS 26.6.2 · PyTorch 2.9.1 · MetalPort 0.33.0 (62158308c1)

Tiled attention setting · auto

FP32 synthetic inference · median ms over 21 calls · lower is better

| Workload | Native PyTorch | MetalPort |
| --- | ---: | ---: |
| Vision · residual convolutions | 1.396 | 1.409 |
| Transformer · feed-forward | 3.881 | 3.886 |
| Dense attention · 1024 tokens | 2.728 | 1.556 |

FP16 grouped attention · median ms over 21 calls · lower is better

| Workload | Native PyTorch | MetalPort |
| --- | ---: | ---: |
| GQA · 1 × 4096 · 16/4 heads · dim 64 | 1.369 | 0.259 |
| GQA · 4 × 4096 · 16/4 heads · dim 64 | 1.448 | 0.415 |
| GQA · 1 × 8192 · 32/4 heads · dim 128 | 8.644 | 0.544 |

FastWan · 81 frames at 480p · 92.44 s total · 73.48 s denoising
MLX 0.32.5 · fused rotary True · runner cdd06356ac · MP4 9328b29f24
