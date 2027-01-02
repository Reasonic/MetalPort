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

## If the Neural Engine fails

Long prompts are read by the GPU and the Neural Engine together. Very rarely the Neural Engine reports an error for a single product: with Muse once in about 10,000 products so far, and the second try worked.

If the second try fails too, answers stay right. A line that begins like this goes to the worker's error output:

> the Neural Engine failed twice at a product

- **Muse** gives this prompt up, and the GPU reads it from the start.
- **Qwen4** goes on, and the GPU calculates this product and all that follow.
- **After that** the GPU reads alone for ten minutes. Then the Neural Engine gets another try.

What people notice is that the first word of a long question comes later. For 3,900 tokens on the M4 Max (engine alone, one run each):

| Model | Both together | GPU alone |
|---|---:|---:|
| Muse | 5.2 s | 17.7 s |
| Qwen4 | 2.0 s | 2.5 s |

If the line comes back every ten minutes, the Neural Engine fails for good. Restarting the Mac may help, but nobody has tested that.
