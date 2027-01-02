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
| 300 tokens | 200 ms | 195 ms |
| 400 tokens | 256 ms | 234 ms |
| 600 tokens | 369 ms | 318 ms |
| 1,060 tokens | 661 ms | 517 ms |
| 3,900 tokens | 2,427 ms | 1,875 ms |

These times are for the engine alone, without a server and without the draft model, with prompts right behind each other. Each is the middle of seven runs. The last line is the mean of two, each the second prompt after a start.

**From which length.** The program uses both chips from 600 new tokens on. In this test both together were faster from 300 on, but the first prompt after a pause hasn't been timed yet.

**What is rounded.** The Neural Engine gets these weights as INT8, with one step for each output, and the inputs with 15 bits. The two products are the delta net's input (30 layers) and the attention's queries (10 layers).

**What that costs in accuracy.** Change of perplexity against llama.cpp, with one standard error. Four texts, each read once, with 3,000 scored tokens each. 3,000 tokens stand in front of the scored ones:

| Text | Both together | GPU alone |
|---|---:|---:|
| All four | +0.36 ± 0.21% | +0.21 ± 0.20% |
| Code | -0.01 ± 0.23% | +0.01 ± 0.27% |
| Docs | +0.27 ± 0.47% | +0.61 ± 0.47% |
| German | +0.11 ± 0.26% | -0.15 ± 0.22% |
| Thai | +1.06 ± 0.58% | +0.38 ± 0.56% |

Our limit is +1% with two standard errors, for all texts together:

| Prompt | Both together, with two errors | GPU alone, with two errors |
|---|---:|---:|
| 300 tokens | +0.61% | +0.54% |
| 3,000 tokens | +0.77% | +0.61% |
| 3,000 tokens, read in two parts | +0.84% | +0.44% |

**Thai got a larger test of its own.** In the table it is the worst text, and with the prompt read in two parts it was at +1.39 ± 0.85%. So we read 22,000 new tokens of Thai, each behind 3,000 others, with the prompt whole and in two parts. This is the mean of both:

| Thai, larger test | Both together | GPU alone |
|---|---:|---:|
| Everyday texts, written by an AI model | -0.32 ± 0.36% | -0.36 ± 0.29% |
| Help and legal texts from macOS | +0.15 ± 0.15% | +0.11 ± 0.14% |
| All | -0.12 ± 0.22% | -0.16 ± 0.18% |

With two errors, both together are at +0.32%. Against the GPU alone, the Neural Engine changes Thai by +0.04 ± 0.20%. So the larger test doesn't confirm the loss of the smaller one.

**What we compare with.** llama.cpp rounds too. Read in pieces of 16 tokens instead of 2,048, almost every score changes a little, and the perplexity of a single text by up to 0.6%. So we compare with the mean of these two readings. Against the one in pieces of 2,048 alone, the three figures with two errors are +0.77%, +0.82% and +0.91%. Cutting the prompt at another place changes nothing in llama.cpp: none of 12,000 scores differed (German and docs).

**The first word can differ from the GPU's.** In our test of 3,900 tokens it did, and there the choice was nearly a tie: 24.3% against 20.3% on the GPU alone. When the GPU alone cut the same prompt in other places, both words had exactly the same score. With 2,000 tokens the first word differed too, but we didn't note how close that one was.

**Memory.** At its peak the engine takes 288 MB more than with the GPU alone. In the finished worker, kept chats and the Neural Engine together take 0.82 GB beside the running chat, and our limit is 1.0 GB. The whole Mac used up to 1.09 GB more, as macOS counts a part of it outside of the process.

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

**A product that never comes back**, without any error, holds up its prompt. We haven't seen this happen. After 60 seconds without a sign of life the server ends the engine, the requests under way end with an error, and the next question starts it again ([the way back](NATIVE_ENGINE.md#metalports-own-engine)). That was tested with an engine halted from outside, not with such a product.
