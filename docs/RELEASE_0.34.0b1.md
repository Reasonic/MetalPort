# MetalPort 0.34.0b1

A beta of the MetalPort Engine for one user on one Mac. [Install it](BETA.md)

## New

- **Two modes.** Exact mode is the default and gives the scores of llama.cpp b13044. Fast mode is an experiment.
- **Faster long prompts on M5.** Exact mode read a 2,048-token Muse Glimmer prompt 53 to 57% faster than llama.cpp (three rounds, macOS 26).
- **One build for M2 and M5.** Kernels that need the M5's matrix unit stay off on other chips.
- **Drafting with a second model** (DFlash2), only where exact scores are proven.
- **The server recovers.** After a failure the next request loads the model again. Silent clients no longer block others.
- **Reasoning** arrives in its own field for models that think.
- **A check for your own Mac**, `validation/gguf/beta_check.py`.

## Checked

- M5, Qwen3.5 9B, and M2, Qwen3.5 0.8B and 9B: equal scores, tokens and text, server, recovery and a small CUDA script. [Results](../evidence/beta/README.md)
- Not checked: hours of use, M1, M3 and M4, and the larger PyTorch models with this version.

- Each push to `main` starts the CPU tests on GitHub. They do not use a GPU.

## Changed

- The server no longer shares prompt beginnings between chats unless you ask with `--shared-mb`.
- PyTorch and CUDA compatibility keeps its commands and options.
