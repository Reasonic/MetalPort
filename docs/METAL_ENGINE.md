# Our own Metal engine

Notes for the engine in `metalport/gguf/core`. It is still being built, and the [released engine](NATIVE_ENGINE.md) doesn't use it yet.

## Weights stay ready

macOS takes a model's weights out of the GPU's reach 1 to 2 seconds after the last work, and the next question then waits until they are back. So the engine asks for them again twice a second, for 180 seconds after the last work. After that it lets go, and the next question waits once.

| First word after 5 s of rest | Kept ready | Not kept |
|---|---:|---:|
| Qwen4, 50 tokens, M4 Max | 91 ms | 350 ms |
| Muse, 190 tokens, M4 Max | 700 ms | 903 ms |
| Muse, 180 tokens, M5 | 1,258 ms | 1,384 ms |

These times are for the engine alone, without a server. The Muse rows come from an earlier build, so only compare the two columns.

**What it costs**

- **Memory:** the whole model stays in memory during those 180 seconds, about 20 GB for Qwen4, so other programs have less. How macOS shares it out when memory runs short hasn't been tested.
- **Processor:** 0.07 ms per request for Muse on the M4 Max, twice a second. That is about 0.014% of one core (calculated).
- **Power, and the speed of writing:** not measured yet.

`CORE_KEEP=seconds` changes the 180 seconds. `CORE_KEEP=0` turns it off, so macOS can take the memory back sooner. Before macOS 15 the system has no such request, so this part does nothing there.

## Qwen4 reads long prompts with both chips

The Neural Engine calculates two products of every layer that has them, and the GPU does all the rest. The prompt is cut into pieces of about 1,000 tokens, and two pieces take turns: while the Neural Engine works on one, the GPU works on the other.

| Prompt, M4 Max | GPU alone | Both together |
|---|---:|---:|
| 1,060 tokens | 669 ms | 521 ms |
| 3,900 tokens | 2,432 ms | 1,878 ms |

These times are for the engine alone, without a server and without the draft model. "Both together" is the middle of two runs, "GPU alone" is one run.

**What is rounded.** The Neural Engine gets these weights as INT8, with one step for each output, and the inputs with 15 bits. The two products are the delta net's input (30 layers) and the attention's queries (10 layers).

**What that costs in accuracy.** Measured with the delta net's product only. The version that also has the attention's queries hasn't been measured yet.

| Perplexity against llama.cpp, 3,000 tokens, four texts | Change | With two standard errors |
|---|---:|---:|
| All together | -0.12% | +0.42% |
| Code | +0.05% | +0.47% |
| Docs | +0.40% | +1.34% |
| German | +0.67% | +1.64% |
| Thai | -1.57% | -0.65% |

Our limit is +1% with two errors, for all texts together. Docs and German alone are above it, so for them these texts can't rule out a loss of more than 1%.

**The first word can differ from the GPU's.** In our test of 3,900 tokens it did, and there the choice was nearly a tie: 24.3% against 20.3% on the GPU alone. When the GPU alone cut the same prompt in other places, both words had exactly the same score. With 2,000 tokens the first word differed too, but we didn't note how close that one was.

**Memory.** At its peak the process takes 291 MB more than with the GPU alone, again with the delta net's product only.

**Stopping.** A stop takes effect between two calls. The longest call took 1.04 s.

## If the Neural Engine fails

Long prompts are read by the GPU and the Neural Engine together. Very rarely the Neural Engine reports an error for a single product: with Muse once in about 10,000 products so far, and the second try worked.

If the second try fails too, answers stay right. A line that begins like this goes to the worker's error output:

> the Neural Engine failed twice at a product

- **Muse** gives this prompt up, and the GPU reads it from the start.
- **Qwen4** goes on, and the GPU calculates this product and all that follow. If it was the first product, the answer has the same bits as with the GPU alone.
- **After that** the GPU reads alone for ten minutes. Then the Neural Engine gets another try.

What people notice is that the first word of a long question comes later. For 3,900 tokens on the M4 Max (engine alone, one run each):

| Model | Both together | GPU alone |
|---|---:|---:|
| Muse | 5.2 s | 17.7 s |
| Qwen4 | 2.0 s | 2.5 s |

If the line comes back every ten minutes, the Neural Engine fails for good. Restarting the Mac may help, but nobody has tested that.

**Not covered yet:** a product that never comes back, without any error. Then the prompt hangs. We haven't seen this happen.
