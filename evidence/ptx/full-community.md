**metalport-community-v1 · Apple M5 · 10 GPU cores · 32 GiB**
MPS · macOS 26.6.2 · PyTorch 2.9.1 · MetalPort 0.33.0 (04d2b3c3e7)

Tiled attention setting · auto

FP32 synthetic inference · median ms over 21 calls · lower is better

| Workload | Native PyTorch | MetalPort |
| --- | ---: | ---: |
| Vision · residual convolutions | 1.409 | 1.416 |
| Transformer · feed-forward | 3.892 | 3.892 |
| Dense attention · 1024 tokens | 2.877 | 1.587 |

FP16 grouped attention · median ms over 21 calls · lower is better

| Workload | Native PyTorch | MetalPort |
| --- | ---: | ---: |
| GQA · 1 × 4096 · 16/4 heads · dim 64 | 1.391 | 0.253 |
| GQA · 4 × 4096 · 16/4 heads · dim 64 | 1.451 | 0.431 |
| GQA · 1 × 8192 · 32/4 heads · dim 128 | 8.748 | 0.561 |

FastWan · 81 frames at 480p · 95.74 s total · 76.88 s denoising
MLX 0.32.5 · fused rotary True · runner cdd06356ac · MP4 9328b29f24
