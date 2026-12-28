# Checks before the merge of 27 December 2026

Made with `python -m validation.gguf.beta_check` on a MacBook M5 (macOS 26.6.2) and a MacBook M2 with 16 GB (macOS 15.7.9). Both used the same build.

| Mac | Model | Scores | Tokens | Server and recovery | CUDA script |
|---|---|---|---|---|---|
| M5 | Qwen3.5 9B Q4_K_M | passed | passed | passed | passed |
| M2 | Qwen3.5 0.8B Q4_K_M | passed | passed | passed | passed |
| M2 | Qwen3.5 9B Q4_K_M | passed | passed in the second run | passed | passed |

The first token test with the 9B model on the M2 failed with a compute error of llama-server. The check kept our engine loaded while llama-server loaded its own copy, and the Mac has 16 GB. The check now loads them one after the other, and the step passed.

The speeds in the files come from single runs while other programs were in use. Do not use them as benchmarks.
