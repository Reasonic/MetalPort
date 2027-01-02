# MetalPort Engine

**Beta 0.34.0b1.** New here? Start with the [install guide](BETA.md). This page lists every option and the measurements. [What is new](RELEASE_0.34.0b1.md)

A local, single-user engine for greedy text generation from decoder-only GGUF models on Apple silicon. It keeps the model resident, streams text, reuses prompt state within a session and can verify several proposed tokens in one target pass. Each instance owns one model, one worker and one request at a time.

MetalPort owns the request loop, proposal policy, verification, rollback, caching and metrics. It still uses llama.cpp b13044 for the GGUF loader, tokenizer, chat templates, graph execution and state operations. The regular GGUF server remains the default. Existing CUDA compatibility and PyTorch code paths are unchanged.

## Build and try it

Use a checkout, Python 3.11+, CMake, Ninja, Apple command line tools and the [pinned b13044 source and macOS ARM64 release](QWEN4_METALPORT.md#build-once). Use trusted local source trees, libraries and models. The commands below assume that `src`, `release` and `model` point to the extracted source tree, directory containing the official server and libraries, and your GGUF file or first shard. The build needs a new directory outside both input trees. The commands on this page ran on a 10-core M5 with 32 GB. The beta was also [checked on an M2](../evidence/beta/README.md).

**Two builds.** The commands here make the verification build, for drafting tests and the older measurements below. The beta uses `build_modes`, which makes [exact and fast mode](#exact-and-fast-mode) together.

```sh
python -m pip install .
backend="$HOME/Library/Caches/MetalPort/engine-b13044"
python -m validation.gguf.build_engine --source "$src" --release "$release" --out "$backend"
metalport gguf run --engine native --backend "$backend" --model "$model" \
    --prompt "Give me two ways to use fresh basil." --tokens 64 --verify --stats
```

Verification runs the stock server separately and checks input IDs, output IDs and text before printing. Use `--stream` without `--verify` for incremental output. To add a worker to an existing `gguf build` directory, use `metalport gguf build-engine --source "$src" --backend "$backend"`. For speculation, use the dedicated verification build above. Ordinary packed kernels changed some scores during multi-token evaluation.

### Keep the model in memory

```python
from metalport import Engine

with Engine(model, backend=backend, context=4096, cache_mb=256) as engine:
    for _ in range(2):
        for piece in engine.stream("Summarize what a compiler does.", max_tokens=64):
            print(piece, end="", flush=True)
        stats = engine.last_result["stats"]
        print(stats["first_ms"], stats["fresh_n"], stats["cache_n"])
    engine.reset()
```

Model and backend are local paths. Pass text, a list of role/content messages, or use `generate_ids` with token IDs. Only one request can run at a time. Consume a stream fully. Closing an unfinished Python stream terminates the worker to discard pending data. Call `engine.reopen()` to load the model again. It returns `False` if the worker is still running. A reset clears model state, host checkpoints and measured routes.

Prefix reuse is off by default. Set a budget of 1–1,024 MiB to retain up to four sequence snapshots in memory. The budget covers retained snapshot data. Total process memory also includes model weights, runtime state and scratch buffers. The worker checks exact IDs and batch boundaries and restores the longest eligible checkpoint. Hybrid checkpoints may leave a short tail to recompute. Snapshots stay in this worker. You can combine the cache with an explicit predictor on a verification build. Reusing a prefix makes fresh prompt throughput incomparable, so cache hits report a null prompt rate.

For example, set `predictor="lookup", cache_mb=256` on the same Python instance. Lookup rebuilds its index from committed IDs on each request. A stateful predictor must save and restore its own state alongside the target. The Qwen4 plugin stores the draft sequence and the previous hidden row. The two histories share one budget. A request evaluates the prefix again when a checkpoint is too large, incompatible or incomplete. The local HTTP service keeps caching disabled.

Use `first_ms` and `wall_ms` to compare complete requests. `save_ms` includes any pending work the host has to wait for. `restore_ms` covers checkpoint lookup and restoration. See [fresh and repeated M5 requests](ENGINE_REUSE.md) for the measured costs and limits.

### Serve a local application

```sh
metalport gguf serve --backend "$backend" --model "$model" --context 4096 --port 8080
```

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"metalport","messages":[{"role":"user","content":"Explain gravity briefly."}],"temperature":0,"max_tokens":64,"stream":true}'
```

The loopback API implements text-only chat completions and `GET /v1/models`. It is unauthenticated, serial and intended for a trusted local client. Requests that arrive together wait for each other. Sampling, tools, images, parallel requests and remote deployment are outside this version.

**[MetalPort's own engine](#metalports-own-engine)** answers up to eight requests at once and can choose tokens with a temperature:

| Setting | Range | If it is not named |
|---|---|---|
| `temperature` | 0 to 2 | 0: always the best token. The other three then have no effect |
| `top_p` | above 0 up to 1 | 1, off |
| `top_k` | whole number from 0 | 0, off |
| `seed` | whole number from 0 to 2^64-1 | another one for each answer |
| `stop` | a text, or a list of up to four | no stop text |

With the same seed a question gets the same answer, except for the case below. Values outside the range get HTTP 400 with the name of the setting. The worker built on llama.cpp refuses all five, except `temperature: 0` and an empty `stop`.

An answer ends before the first stop text, also when that text spans several tokens, and a stream never sends a part of it. Stop texts are looked for behind the reasoning.

**Settings that many programs always send** cause no error if they change nothing: `null`, penalties of 0, `n: 1`, `logprobs: false`, an empty `tools` list, `tool_choice: "auto"` and the like. Other penalties and real tools are refused. The `content` of a message may be a list of text parts, which are joined as they are. Pictures and sound are refused. This holds for both workers.

**The same question can get a slightly different answer** when two words are practically tied. In fast mode the last digits of the calculation depend on how many tokens the chip handles together, and that changes with kept beginnings, guesses and other chats. In one trial on an M5, MetalPort's own engine and Splash 1.9.3 each wrote another text when the same question was asked again.

**Reasoning.** `--reasoning auto` returns the reasoning of models that think in its own field, `reasoning_content`. `split` always tries to, `raw` leaves the text as the model wrote it. The split uses llama.cpp's parser for the model's chat template.

**Shared beginnings.** `--shared-mb 64` lets chats with the same system prompt read it once. The number limits the memory for this. It is off by default, because equal score digests are shown only on an M2 with Qwen3.5 0.8B and a 2-bit Muse Glimmer. It only works on a server that nobody else can reach. 64 MiB hold one beginning of 365 tokens on Qwen3.5 9B (64.7 of 67.1 MB), so give larger models more. Not tested with Qwen4.

**The model's own system prompt.** Muse's chat template puts about 150 tokens before the first user message, with today's date. In fast mode the server reads them when it has nothing to do, and again when the date changes. On an M4 Max a question of 190 tokens then starts after 0.35 instead of 0.70 s. Longer prompts gain nothing. Exact mode does it only where the score digests were shown to stay the same: Muse Glimmer Q4_K on an M4 Max and an M5. `--beginning off` turns it off.

**Chats in memory.** On by default in fast mode for Qwen4, and for Muse Glimmer on an M4 Max ([its checks](#muses-kept-chats)). Off for Muse Glimmer on other chips and for other models. `--chats-mb 1024` turns it on there. With it the next question of a chat reads only what is new, also when other chats came between. After an answer the chat is copied, and another one can use the engine. Chats with the same system prompt read it once. Measured on an M4 Max with Muse Glimmer and two chats in turns, about 120 new tokens each time:

| Chat length | First text, read in full | First text, chat kept | Copy | Bring back | Memory for two chats |
|---|---:|---:|---:|---:|---:|
| 1,000 to 1,300 tokens | 2.1 to 2.2 s | 0.6 to 0.7 s | 2 to 6 ms | 7 to 31 ms | 0.2 GB |
| 3,700 to 3,900 tokens | 5.2 to 5.5 s | 0.6 to 0.7 s | 5 to 17 ms | 11 to 37 ms | 0.5 to 0.7 GB |

- The copies take half of the memory that the graphics chip has left after the model, at most 768 MiB. `--chats-mb` sets another limit, also a higher one, which also never goes beyond what is left. The points from which the running chat can go on count as well, 80 MB each for Qwen4 and up to three of them. The oldest chats leave first, and their memory goes back to macOS at once. When macOS runs short of memory, all copies go, within about a second while an answer is written and within 5 seconds otherwise. A Mac with little memory left keeps fewer chats or none. Qwen4 with DFlash2 on an M4 Max with 36 GB: the last three of eight chats of 3,800 tokens went on from memory with `--chats-mb 1024`, all eight with `--chats-mb 8192`, and nothing was swapped out. 0 reads every prompt in full.
- **With reasoning on, a follow-up takes longer.** Most programs send only the visible text of earlier answers back. The prompt is then no longer the one the kept chat ends with, so the last visible answer has to be read again with the new question. Qwen4 with DFlash2 on an M5, chats of 1,000 and 4,000 tokens, first text: 217 to 228 ms with 40 new tokens, 255 to 304 ms with 102 and 351 to 396 ms with 189 (measured with a build before this release, other chats in between). Read in full it took about 0.8 and 2.5 s. An answer of 200 visible tokens alone therefore adds about 0.15 s, a longer one more. A program can send the reasoning back in `reasoning_content`: the chat templates of Muse Glimmer and Qwen4 then keep it in the prompt, which makes the prompt longer.
- <a id="muses-kept-chats"></a>**Muse Glimmer's checks on an M4 Max** with 36 GB, Q4_K, at most 768 MiB of copies, all with the build `backend30c`:
  - Chats stay apart: after another chat with secrets, 9 of 9 answers were the same for 48 tokens as from an engine that never saw it, and none held a secret. In fast mode 149 tokens came from memory, all of them the chat template's own beginning. Two earlier runs failed because the test did not allow for that beginning.
  - A prompt read in the same pieces without keeping gave the same answer in 8 of 8 chats, up to 64 tokens, with DFlash2 and without drafting. So did a prompt read in full.
  - What a chat remembers: a first check had too little to say. Its answers were cut off while the model was still thinking, and only six runs asked a kept chat for something. In all six the right fact stood in the thinking. A second check, which asked for finished answers, with prompts of up to 599 tokens, **failed**: 7 of 8 were finished, and one was still thinking after 1,500 tokens. Long thinking also happens without kept chats: the same question, read in full in exact mode, was not finished after 1,500 tokens either. A third check, with a control and up to 4,000 tokens per answer, **passed**: six chats with four follow-up questions each, prompts of 609 to 701 tokens, asked with kept chats and read in full. All 24 answers were finished and right both ways, none named another chat's secret, and all 24 went on from the kept chat. Word for word only 2 of 24 were equal, which is fast mode's usual way. In exact mode, which keeps no chats, all 6 answers were the same to the last token with the option on and off.
  - Memory: the engine took 20.54 GB at most, against 19.73 GB with nothing kept, and nothing was swapped out. Of eight chats of 3,784 tokens two fit (0.30 GB each). The others were read again in about 5.1 s.
  - Accuracy of the answers, measured with an earlier build (`backend30b`) and a test program that reads like a kept chat: perplexity +0.04% against stock llama.cpp, upper end with two standard errors +0.08%. With each chat read in one go it was +0.05% and +0.11%. These are 12 chats with code, manual pages, German and Thai of about 2,150 tokens each, 9,216 tokens in the answers of turns 2 to 4, at most 256 per answer, with the reasoning left in the chat.
  - Not tested with questions yet: what a chat of more than about 700 tokens remembers. Not measured yet: whether keeping delays the first question of another chat, as [measured for Qwen4](#first-question-cost).
  - Not measured yet: the accuracy with `backend30c`, with longer texts, with longer answers, and when a program sends back only the visible text, as most do.
- `--read-ahead 32` reads that answer right after the answer, 32 tokens at a time, and stops when a request comes. Another chat then waits for one such piece at most. A program that sends the reasoning back for the first time in a chat gains nothing: that answer is read once more. Off by default, because it is not measured yet.
- **Exact mode keeps no chats. It reads the whole chat again for every question.**
- The batches differ from those of a new chat, so an answer can differ in fast mode's usual way. What comes back from memory is what was read. On an M4 Max two chats took turns, and each was compared with the same prompt read in the same batches without keeping anything. The state of the model and of its draft, all scores, all tokens (up to 800) and every check of drafted tokens had the same bits. This holds for Muse Glimmer with DFlash2 and for Qwen4 with DFlash2 and with MTP, prompts of 438 to 599 tokens. Changing one token of the prompt was noticed each time. An earlier run of this test **failed** for Muse: its scores and, after 610 tokens, its words were others. There the last kept token had been read together with two guesses, and in the comparison by itself. That alone changes the last bits. Not compared this way on an M5 or with longer chats.
- **In fast mode the same question can get another answer the second time**, with and without kept chats. Seen with Muse Glimmer on an M4 Max. The engine remembers the markup that the last answers began with and reads it together with the end of the next prompt, which saves a few steps. The first answer after a start has no such markup, so its last batch has other rows and rounds differently. In the case we looked at, the two best tokens had 49.9 and 49.3% at one place, and the first answer went on with another one than the second. The second and the third were the same. Qwen4 and exact mode do not use this markup.
- After an answer of a single token (`max_tokens` 1) the draft has not read the chat, because such an answer is made without it. In the case measured, the next answer was the same but needed more checks: 227 instead of 201 for 800 tokens with Muse Glimmer.
- <a id="first-question-cost"></a>**What keeping costs the first question of another chat.** Qwen4 with DFlash2 on an M4 Max, questions of 50, 100 and 190 tokens, medians with kept chats against without: 2 to 4 ms later right behind the answer of a long chat (limit 10 ms), and within 2 ms one second after it (limit 5 ms). The first of three runs **failed** the second limit with +8 and +10 ms, most likely because its first questions ran with kept chats and the first ones are slower in any case ([new texts](#new-texts)). In the third run they ran without kept chats, and then the questions without were the slower ones. The figures here are from runs 2 and 3, and from runs 1 and 3 they are the same within 3 ms.
- **On an M5 a kept chat rarely gives word for word the answer of a prompt read in full.** Without drafting 2 of 16 answers of up to 64 tokens were equal, with DFlash2 1 of 16. On an M4 Max it was 16 of 16. What is kept has no fault: a prompt that is read in the same pieces without keeping gives the same answer in 16 of 16. The M5 rounds differently when it reads many tokens at once. [What this does to the accuracy](#accuracy-in-chats)
- Memory of the whole Mac at its highest, Qwen4 with MTP and the default limit, against the same without kept chats: 0.65 GB more on an M4 Max and 0.41 GB more on an M5 (medians of three visits, limit 1.0 GB). With 1 GiB of copies it was 1.29 GB more on the M4 Max, over the limit.
- Chats stay in the engine's memory and are not written to a file. `curl -X DELETE http://127.0.0.1:8080/v1/chats` forgets them, and so does the end of the server. Web pages cannot call it.
- `--chats-dir FOLDER` also keeps the chats in files, so that they outlive the server and more of them fit. **The text of the chats is then on the disk, and the files are not encrypted.** Only your user can read them, but a backup of the folder, for example with Time Machine, contains the chats. A folder that the server creates is for your user only too. One that was there before keeps its rights. Files are written after five seconds without a request. They take at most 8 GiB, or `--chats-disk-mb`, and the oldest leave first. Files of another model or build are not loaded. They count for the limit too. `DELETE /v1/chats` deletes the files of every model in that folder.
- Answer times show whether a text was read before. Programs that serve several people can send a `cache_salt` with each request: different salts share no chat. Only the model's own system prompt stays shared. Our own engine keeps to this too: the same text with salt a, with salt b and without one was read in full each time, and asked again each found only its own (Muse Glimmer on an M4 Max, one run). With Qwen4 on an M4 Max, a kept chat of 941 tokens was asked for with another salt, with an empty one and with none, 12 times in each of three runs: 0 tokens of it were known each time, while the chat itself went on from all 941.
- With `"stream_options": {"include_usage": true}` the last event of a stream has the token counts, with the kept ones as `cached_tokens`.

**After a failure.** If the engine stops, for example because memory runs out, the running request gets an error. A broken stream ends with an `error` event and no `[DONE]`. The next request loads the model again. The reason appears in the terminal of the server and not in the answer, because it can hold local paths. A client that stays silent for 30 seconds is disconnected.

## Choosing a faster path

See [Q6 and Q8 verification experiments](VERIFICATION_SCHEDULES.md) for optional builds, paired M5 timings, and cases where faster kernels had little effect on request time.

The default `direct` path uses the target alone. `lookup` searches the prompt and committed output for an earlier suffix and proposes the tokens that followed it. `adaptive` is experimental. It varies depth using observed time and acceptance in 16-cycle windows and can stop proposing. The target scores the full vocabulary and emits its own greedy decisions. A mismatch commits the corrected token and discards unused state. Batch math can still change scores on an untested graph.

Use `auto` from Python to qualify a route on the actual machine. Supply two or more independent, representative prompts in each workload class. Time calibration separately. It can cost more than a short session saves.

```python
with Engine(model, backend=backend, context=4096, predictor="auto", depth=7) as engine:
    samples = []
    for prompt in training_prompts:
        engine.generate(prompt, max_tokens=1, predictor="direct")
        samples.append(engine.last_result["input_ids"])
    reports = engine.calibrate(samples, max_tokens=64, predictor="lookup", depths=(3, 7))
    print(engine.routes, engine.route_depths)
    print(engine.generate(new_prompt, max_tokens=64))
    print(engine.last_result["stats"])
```

A class uses power-of-two prompt and output length ranges and whether more than half the last 512 adjacent token pairs repeat. Classes are local to the resident model and configuration. Each prompt needs matching token IDs, text and a SHA-256 digest of every retained FP32 vocabulary score during the untimed audit. Five or more fresh, alternating timed pairs must agree on text and token IDs. The candidate must actually propose tokens, win a majority, and save at least 3% at the median and more than twice the median absolute deviation. A miss disqualifies the class. An unqualified class stays direct. Calibration provides evidence on similar work, never a guarantee for every new input. GPU selection cannot qualify a route because it skips the host score audit.

Supply `depths` to measure multiple proposal lengths with one loaded worker. Use distinct positive integers up to the worker’s configured depth. Rebuild older workers for this option. The engine compares every depth with direct generation, reverses the order across prompts, then picks the qualifying depth with the best worst-case median savings. Ties favor fewer proposals. Omit `depths` for a single fixed-depth calibration. The `depth` statistic reports the starting limit. Zero means direct generation. Keep the cache off during calibration. A cached session ignores fresh-request routes and stays direct in `auto` mode.

### Exact and fast mode

`exact` is the default and keeps the reference scores. `fast` rounds intermediate values to gain speed, so its scores differ and an answer can differ too. Choose it when you start, or switch a running engine:

```sh
metalport gguf install-modes --exact "$exact_build" --fast "$fast_build" --stock "$release" --out "$backend"
metalport gguf run --engine native --backend "$backend" --model "$model" --file prompt.txt --mode fast
metalport gguf serve --backend "$backend" --model "$model" --mode fast
```

```python
with Engine(model, backend=backend, mode="fast") as engine:     # or "auto"
    engine.generate("Summarize what a compiler does.")
    engine.set_mode("exact")     # reloads the model
```

- `python -m validation.gguf.build_modes --source "$src" --release "$release" --out "$backend"` builds both modes from source. `install-modes` combines two builds you already have. `--stock` is only needed for `--verify`.
- `--mode auto` takes fast mode where its loss of quality was measured and is small, and exact mode everywhere else. It says at start which one it took and why. That is Muse Glimmer Q4_K and Qwen4 IQ4_XS on an M4 Max and an M5, and Qwen4 IQ4_XS on an M5 Max. An M2 stays exact, because fast mode gains nothing there. Other chips and files were not tested and stay exact too. With `--verify` it takes exact mode.
- Fast mode only runs architectures that passed a quality test. Those are Qwen4 (`qwen4exp`) and Muse Glimmer (`muse-glimmer`) today. For another model use exact mode, or accept the risk with `--allow-untested`.
- The two modes are separate libraries. Exact mode refuses a library labelled fast, and fast mode never falls back to exact silently. The label holds the hashes of the files it belongs to.
- `set_mode` checks the new library first, then reloads the model and drops saved prompts and measured routes. The mode cannot change per request.
- `--verify` and `calibrate` compare exact answers, so they refuse fast mode.
- **What exact means with drafting:** exact mode gives the same scores as stock llama.cpp checking one token at a time. Stock itself rounds slightly differently when it checks several tokens together. Measured with Qwen4 (IQ4_XS) on an M4 Max, one text, one run per row, positions whose scores equal those of stock at 1 token, bit for bit:

  | Tokens checked together | llama.cpp b13044 | Exact mode |
  |---|---|---|
  | 1 | reference | 48 of 48 |
  | 2, 4 or 8 | 0 of 48 each | 48 of 48 each |
  | 3, 6 or 7 | 0 of 42 each | 42 of 42 each |
  | 5 | 0 of 40 | 40 of 40 |

  Stock's differences are tiny: at most 0.002 per score, KL at most 1.1e-11, and always the same most likely token. Exact mode was slower than stock here from 5 tokens on: 48 ms against 33 for 8 tokens.
- On the M5 Max, fast mode read a 16K prompt at 5,899 tokens/s and exact mode at 4,221. See [the M5 Max results](M5_MAX_FINAL.md) for quality and complete request times. Those numbers come from separate builds. The [check before the beta](../evidence/beta/README.md) used exact mode only.

### MetalPort's own engine

In fast mode two engines can answer. One is built on llama.cpp, and exact mode always uses it. The other is our own, written from scratch for Metal. It runs the model, the draft and the chats itself, and takes only the tokenizer and the chat templates from llama.cpp.

**It is turned on step by step.** The table below says where it is the default now. It becomes the default for each chip and model by itself, as soon as it is better there than llama.cpp's engine and these have passed: right answers, nothing mixed between chats, no crash or hang after stopped answers, memory within its limit, the way back, and the older server tests. What else is missing is [named below](#what-is-checked-and-what-is-not).

| `--fast-engine` | What answers in fast mode |
|---|---|
| `auto` (default) | Our own engine where it is on the list below and has all settings you gave. Otherwise, or if it does not start, llama.cpp's |
| `metalport` | Our own engine, on any chip, from macOS 26 on. Older systems were not tested. If it does not start, the command ends with the reason |
| `llama.cpp` | The engine of the releases until now |

| Taken by `auto`, from macOS 26 on | M4 Max | M5 |
|---|---|---|
| Muse Glimmer Q4_K | yes | not yet |
| Qwen4 IQ4_XS | yes | not yet: it reads long prompts slower than llama.cpp's engine (3.6 against about 2.8 s for 3,900 tokens, a build of 1 January 2027) |

Each entry is one line in `OWN_LINES` in `metalport/gguf/modes.py`, turned on or off alone.

Everything else stays with llama.cpp's engine: exact mode, other models, other files of these models and other chips.

**Before macOS 26** it stays with llama.cpp's engine too, until somebody has really run ours there. We have no Mac with macOS 13 to 15 to do that. Compiling the kernels for these systems is not enough.

**It needs a separate DFlash2 draft model**, because it has no other way to draft: `--plugin dflash2 --predictor draft --draft-model FILE`. Without one, llama.cpp's engine answers, and the start message says what to add.

**Which one answers** is in the start message with the reason if it isn't our own, and in `GET /v1/engine`:

```json
{"object": "engine", "engine": "llama.cpp", "mode": "fast", "reason": "it was not tested with this muse-glimmer file on this chip (M2)", "left_out": [], "switched_off": [], "hangs": 0, "message": null}
```

- `left_out` names kernel files of our own engine that this Mac cannot compile. It then uses slower ways for these parts.
- `switched_off` names parts that it has switched off while it runs, for example after an error, if the worker reports them.
- `hangs` is how often the server ended it because it gave no sign of life.
- `message` is the last thing it reported, with `text` and `time`. It stays after a change to llama.cpp's engine.

The server writes each of these messages to its own log as it comes, with "MetalPort's own engine:" in front. After 20 in a minute it only writes how many more there were. They hold no text of a chat. Messages of llama.cpp's engine are not in the log, only its reason if it stops. **That reason can hold a piece of an answer:** if the worker of llama.cpp's engine dies, up to 1,024 bytes of its last output appear in this log on your Mac, and llama.cpp's chat parser writes answers there that it cannot read.

For our own engine these parser messages are turned off. In a check with Muse Glimmer on an M4 Max, 10 invented words were in the chats, and none of them was in the server's log, in the worker's own output or in any file that had changed in the folders searched: temporary files, crash reports and the caches of macOS's graphics software and of this engine. The check had whole and continued answers, 100 answers cut one token apart, a client that hung up, a stop text, refused requests and a worker ended in the middle of an answer. If our worker dies without a reason, the server would print the end of its output too; in this check that was empty.

**The way back.** Our own engine is given up in these cases:
- Its files are damaged, missing or changed. Their hashes are compared before it starts.
- It refuses to start, for example because memory is short, or it ends without a word.
- It is not ready after 120 seconds.
- It gives no sign of life for 60 seconds while there are requests. Then the server ends it, and the requests under way end with an error. With the next question it starts again. If that happens twice within 10 minutes, llama.cpp's engine answers from then on. The log notes a silence from 15 seconds on. Only time in which the Mac is awake and the server runs counts, so sleep never ends a healthy worker. This needs a worker that shows that it gets on, which its first line says with `"alive": true`.
- It stops later. The answers under way end with an error. From the next question on llama.cpp's engine answers, until you start the program again. One answer never holds text of both.

Its process has always ended before llama.cpp's engine loads the model, so the model is never in memory twice.

llama.cpp's engine in this delivery is the build `backend30c` of 1 January 2027: llama.cpp b13044 with MetalPort's kernels, the same that answers on all other Macs and models in fast mode. The trials with both engines behind the real server used it. The hash of its worker starts with `6897eaab8f63`.

**What is new with it**
- Up to eight requests at once. With llama.cpp's engine they wait for each other.
- `temperature`, `top_p`, `top_k`, `seed` and `stop` in a request.
- Muse's chats are kept in memory on an M5 too, in up to 1 GiB.

**What it does not have.** With one of these settings `auto` takes llama.cpp's engine:
- drafting with a model's own predictor (`--plugin qwen4-mtp`), lookup, or no drafting
- `--depth`, `--draft-sure`, `--batch`, `--cache-mb`, `--shared-mb`, `--gpu-select`

**It gives up its chats more slowly when memory gets short.** llama.cpp's engine drops its copies of other chats as soon as macOS reports that memory is short, also because of other programs. Ours lets resting chats go one by one, the oldest first, about one a second, and all at once when macOS calls it critical. This came with the build for both models (commit 46575847 and later). On an M4 Max that was really short of memory, with the engine from 0ca8649, macOS gave its first warning after the test had taken 10.5 GB. Kept chats then went about one a second, from 566 to 226 MB. All 11 answers before, during and after the warning were right: each named its own chat's word and no other chat's (one run). That run had no Neural Engine, which takes memory of its own, so it was repeated with it. Then the warning came after 8.5 GB, kept chats went from 763 to 226 MB, and again all 11 answers were right (one run). Chats that had left were read again from the start. How much slower that is was not measured. By itself it stays within its own limit for chats, 1 GiB for Muse Glimmer.

**If the Neural Engine fails twice at one calculation** of a long question on an M4 Max, the answer stays right. Muse Glimmer's prompt is read again from the start by the graphics chip, and with Qwen4 it does this calculation and the rest of the prompt. For ten minutes it then reads alone. The engine reports it in `message` and in the server's log. A failure was seen once in about 10,000 calculations with Muse Glimmer, and there the second try worked. [Times and details](METAL_ENGINE.md#if-the-neural-engine-fails).

It cannot do score audits either, so `calibrate` and `--verify` need exact mode, as before. After a way back to llama.cpp's engine, requests with a temperature or a stop text get HTTP 400, because that engine does not have them.

**Build and add it** to an installed backend that has both modes. Without this step llama.cpp's engine answers in fast mode too. [All steps in order](BETA.md#our-own-engine-muse-glimmer-and-qwen4-on-an-m4-max), also the build without Metal and the Core ML models for long prompts of Muse Glimmer:

```sh
zsh validation/gguf/build_own.sh "$own" "$src" "$libs"      # $src: sources of llama.cpp b13044, $libs: a build of them without Metal
python -m validation.gguf.install_own "$backend" "$own" "$new_backend" "$qwen4_models"
```

The last folder holds the seven Core ML models that our engine takes for long prompts of Qwen4 on an M4 Max. Leave it out for Muse Glimmer alone. `zsh validation/gguf/build_qwen4_read_models.sh "$qwen4_models"` makes them in a few seconds, without weights and without reading a model file. Built anew on an M4 Max, all seven were the same as the ones we measured, file by file. Three of them have the names of other models that llama.cpp's engine uses, so our engine gets its own set in `own/share`: a copy of the fast mode's models with these seven in front. That takes about 2 MB, and its label covers every file. Without the seven, answers stay right but long prompts are read more slowly, and the start says so.

`metalport gguf install-modes` takes it with `--own "$own"`. It lies in a folder of its own, `own`, and nothing else in the backend changes. Its kernels are source files that macOS compiles at start.

**What to expect from Muse Glimmer on an M4 Max**, where our own engine is on. Speed first, one request at a time, through each program's local server, against Splash 1.9.3: 12 questions in three rounds with the order changed, 256 tokens for each answer, on 1 January 2027.

| Mean of 12 questions | Our own engine | Splash 1.9.3 |
|---|---:|---:|
| Writing | 89.9 to 91.0 tokens/s | 74.3 to 74.4 tokens/s |
| First word, 178 to 286 tokens, one of 1,002 | 0.38 s | 1.05 s |
| Whole answer | 3.15 to 3.18 s | 4.44 s |

Our time to the first word is shorter partly because the beginning that the chat template adds to every question, 149 tokens, is already in memory. These rounds ran with an early build of that morning. With the build that is turned on, rounds like these were not repeated. Long questions were measured with an earlier one, see [the table below](#long-prompts-neural-engine). On 2 January 2027 the build that is turned on was compared with the version before it, in two visits with the order changed, and is level within our limit of 1%: new questions of about 200, 1,100 and 4,000 tokens had their first text after 0.73, 1.98 and 5.23 s (-1.1, +0.2 and +0.1%), and it wrote 0.6% slower, at 90.2 tokens/s. All 40 texts were the same word for word.

<a id="muse-weak-points"></a>**Known weak points there:**
- Long new questions wait longer than with llama.cpp's engine when several requests run at once: with six at once, 32 s instead of 17 s (medians).
- Answers can stop for 0.6 to 0.7 s when several run at once. Our goal is 0.5 s.
- An answer can choose another word at a near tie when other requests are answered at the same time.
- It needs more free memory: 17.5 GB, and 3 GB stay free beside that. Otherwise llama.cpp's engine answers.
- **Known fault: the check before the start asks for too little.** It counts Muse's weights, but not what the engine takes later for long questions, the Neural Engine and kept chats. On an M4 Max it took up to 21.5 GB, about 4 GB more than was checked. So on a Mac with little free memory Muse can start and then use up the 3 GB that were kept for the system, and about 1 GB beyond. The Mac can become slow then, and macOS may end programs. The version before this one has the same fault. The next one is to count this memory too. Until then, closing other large programs before the start helps.
- **Muse can think longer when the Neural Engine reads the question, and one of six test questions got no answer.** Six questions were asked the way programs do, each once with the Neural Engine and once without. With it, the answers took 431, 1,426, 1,424, 2,371 and 742 tokens, and the sixth was still not finished after 4,000, so this test **failed**. Without it they took 431, 739, 1,071, 1,522, 619 and 2,145 tokens, all finished and right. Six questions are too few to say how large the effect is. The engine of the version before this one gave the same six answers word for word with the Neural Engine, so this version changes nothing here. We had planned to wait for a larger test before this version. After these six comparisons we changed that, because users already have this behaviour. The larger test, with 24 new questions, is still to come, and its result will stand here.
- A second large model in memory: our engine then refuses to start, and what llama.cpp's engine does in that place was not measured to the end.
- With `--chats-mb 0` and a context above about 35,000 tokens, it could refuse a very long question.
- If a Core ML model for long questions is damaged, the graphics chip should read alone. That is read from the code, not tested.
- If the Neural Engine fails twice at one calculation of a long question, the graphics chip reads it again from the start: the same answer, but slower.
- If the chip ever makes an error in the middle of a long question and that question is then stopped, nobody notices at first. The next chat in that memory then ends with an error instead of an answer, together with all others that are being answered, and llama.cpp's engine goes on. That it is an error and not a wrong answer is read from the code and was seen with memory spoiled on purpose, not with a real error of the chip.
- Not tested: a chat that goes on over midnight, mixed use of more than four minutes, a Mac that sleeps during an answer, a test with questions whose answers are known.

**What to expect from Qwen4 35B-A3B IQ4_XS on an M4 Max**, with the build that is turned on, against Splash 1.9.3. One request at a time through each program's local server, three rounds on 1 January 2027 with the order changed.

| First word of a new question, medians | Our own engine | Splash 1.9.3 |
|---|---:|---:|
| about 50 tokens (18 questions) | 90 ms | 92 ms |
| about 190 tokens (18 questions) | 164 ms | 176 ms |
| about 1,100 tokens (6 questions) | 619 ms | 734 ms |
| about 3,900 tokens (6 questions) | 2,004 ms | 2,347 ms |

**Writing is level to slightly faster:** 175.5 against 172.2 tokens/s over 24 texts of 256 tokens. Text by text that is +2.4% (95% range +0.1 to +4.7%), and the three rounds gave -0.1, +3.6 and +3.6%. By our rule, set before, that isn't enough to say that either is faster. In eight more texts, only code and edits, it was 202.1 against 190.1 tokens/s (+2.4%, range -4.1 to +9.4%).

**Against llama.cpp's engine, which answered Qwen4 there before**, both in fast mode with DFlash2, in two visits on 2 January 2027 with the order changed. The same questions for both, medians, and the mean change question by question:

| | Our own engine | llama.cpp's engine | Change |
|---|---:|---:|---:|
| First word, about 50 tokens (12 questions) | 93 ms | 179 ms | 48% less time |
| First word, about 190 tokens (12 questions) | 167 ms | 274 ms | 39% less time |
| First word, about 1,100 tokens (4 questions) | 619 ms | 1,073 ms | 42% less time |
| First word, about 3,900 tokens (4 questions) | 2,001 ms | 3,984 ms | 50% less time |
| Writing, 256 tokens (24 texts) | 167 tokens/s | 114 tokens/s | 37% more |

No question waited longer for its first word than before. In writing the gain depends on the text, from none to 84%.

**Known weak points with Qwen4:**
- It needs much free memory: about 23 GB, and 3 GB stay free beside that. With 36 GB of memory it doesn't start if other programs use more than roughly 14 GB (calculated). llama.cpp's engine answers then.
- **Known fault: the check before the start asks for a little too little.** It asks for 22.46 GB on an M4 Max, and the most we measured is 22.74 GB, about 0.3 GB more. The 3 GB that stay free cover that, unlike [with Muse Glimmer](#muse-weak-points). A `--chats-mb` above 700 takes more, and the check doesn't count that either.
- **Once in seven runs, memory became critical right after the start.** Another program held 19.1 GB, about as much as the check before the start still allows. macOS went to its highest warning before the first answer, and the test ended the engine there, as its rule says. So we don't know what would have happened next. That run started the engine alone, right after the other program had taken its memory. Six more runs with the same amount stayed below that level, with all answers right: three started the same way, and three through the server, a little later. The reason for the one failure isn't known. If another program holds that much, ending it first helps.
- Kept chats and the Neural Engine together take up to 0.82 GB beside the running chat (ten chats of about 3,500 tokens, two runs).
- Only about three chats of 4,200 tokens stay in memory, as all kept chats get 700 MB together. An older chat is read again from the start when it goes on, which takes about 2.1 s at that length.
- Answers can stop for up to 1.15 s when several run at once and long questions are read between them. Our goal is 0.5 s. In 30 minutes with four to eight users at once, 42% of the streamed answers had a pause above that.
- If a long question is stopped while it is being read, the chip finishes the part it is at. That can take up to 1.3 s, and others wait for it.
- The Neural Engine helps from 600 tokens on. Shorter questions are read by the graphics chip alone.
- The same long question can be answered in other words when it is asked again, because the graphics chip and the Neural Engine round differently. The graphics chip reads alone right after the start, until the Neural Engine is ready (0.5 s after the start in one trial), while macOS reports that memory is short, and for ten minutes after the Neural Engine has failed.
- Still running: a test with 1,080 questions whose answers are known, against stock llama.cpp. 46 of its 60 texts are through with our engine on an M4 Max, and it isn't evaluated before the end, so there's no result yet. It uses the engine from commit aa1a07b, before the repair, which gives the same values as the one that is turned on.
- Asking exactly the same question again, as a "try again" button does, reads the whole text a second time. Qwen4 can't go on from the very end of a prompt, only from a state that was kept before it. The second reading leaves such a state, so from the third time on it goes on: on an M4 Max, a question of 941 tokens had 0, 0 and 940 tokens known. The next question of the same chat isn't affected, it had all 941. The second answer can have other words, as its text is read in other pieces. It is no step back in time: llama.cpp's engine, which answered Qwen4 before, took as long for every repetition as for the new question (M4 Max, two texts of each length, one run, the slower of the two):

  | Seconds to the first text | 1,092 tokens, our engine | llama.cpp | 3,892 tokens, our engine | llama.cpp |
  |---|---:|---:|---:|---:|
  | New question | 0.55 | 0.88 | 1.85 | 2.86 |
  | The same again | 0.55 | 0.86 | 1.87 | 2.85 |
  | A third time | 0.02 | 0.86 | 0.02 | 2.86 |
  | The chat's next question | 0.04 | 0.14 | 0.04 | 0.14 |

  For our engine the server's log says how much was known. For llama.cpp it does not, so that it reads everything again is concluded from the times. That engine came from a test build, not from the one that is packed.

Each point is described below. `--fast-engine llama.cpp` brings the engine before back.

#### What is checked and what is not

**Accuracy of Muse Glimmer Q4_K**, against stock llama.cpp b13044. It is fast mode: scores are rounded and answers can differ. Change of perplexity, where more is worse. The limit was set before: the change plus two standard errors must stay below 1%.

| What was read | Mac | Change | With two standard errors |
|---|---|---|---|
| 64 prompts of 1,024 tokens (code, documents, German, Thai), GPU only, in pieces of 33 to 256 | M5 | -0.06% | +0.23% |
| The same 64 prompts with the Neural Engine | M5 | +0.25% | +0.36% |
| 8 prompts of 3,072 tokens (code, documents) with the Neural Engine | M5 | +0.18% | +0.39% |
| 64 prompts of 1,024 tokens, the four kinds of text, with the Neural Engine | M4 Max | +0.11% | +0.20% |
| 8 prompts of 3,072 tokens (code, documents) with the Neural Engine | M4 Max | +0.09% | +0.16% |
| 1,024 tokens behind 1,024 stored ones, the four kinds of text | M4 Max | +0.09% | +0.17% |
| Answers inside 12 chats, read in one go / turn by turn | M5 | not noted | +0.20% / +0.22% |
| Answers inside 12 chats, read in one go / turn by turn | M4 Max | +0.07% / +0.04% | +0.16% / +0.09% |
| The same 12 chats, scored in checks of 8 as when it writes | M4 Max | +0.01% | +0.04% |

On the M5 the first 16 tokens of an answer are clearly a little worse turn by turn than in llama.cpp's fast mode. On the M4 Max, chats read in one go are further from stock than there (mean KL 8.8e-4 against 7.8e-4).

All of these were measured on earlier builds, from the night and morning of 1 January 2027, and none with the build that is packed. Files for long prompts changed since then. On the M4 Max, the prompts with the Neural Engine ran with commit 199d4b31, the answers inside chats with a852db01 (one file differed), and the same chats in checks of 8 with b4c0b73a. The first two of these three will be repeated with an engine that gave the same numbers as the packed one in our comparison. If a repeat misses the limit, we take the packed engine back.

**Accuracy of Qwen4 35B-A3B IQ4_XS**, against stock llama.cpp b13044 on an M4 Max, with the build that is turned on. Prompts from 600 tokens on are read by the Neural Engine and the GPU together. Change of perplexity over four kinds of text together (code, documents, German, Thai), texts that no earlier test had read, each read once:

| What was read | With two standard errors |
|---|---|
| Text behind 300 tokens | +0.61% |
| Text behind 3,000 tokens | +0.77% |
| The same, with the prompt cut at a less usual place | +0.84% |

**Thai was the worst of the four texts**, so it got larger tests of its own. Behind 3,000 tokens it changed by +1.06 ± 0.58% and +1.39 ± 0.85% (one standard error) in the test above, which is over the limit by itself. A larger test with 22,000 new tokens doesn't confirm that: -0.12 ± 0.22%, or +0.32% with two errors. Behind 300 tokens an earlier version was 1.2 to 1.9% worse in three runs on the same Thai text. Two larger tests of this version don't confirm that either: -0.04 ± 0.12% over 40,000 new tokens of help and legal texts (+0.20% with two errors), and +0.06 ± 0.27% over 31 pieces of everyday Thai (+0.59%). The everyday texts of both tests were written by an AI model. [All numbers](METAL_ENGINE.md#qwen4-reads-long-prompts-with-both-chips).

**German was worse in an earlier test.** With four other texts and earlier builds, German lost this much behind 3,000 tokens (1,500 scored tokens, one standard error):

| German, earlier test | Prompt read whole | Read in two parts |
|---|---:|---:|
| GPU alone | +0.59 ± 0.52% | +1.12 ± 0.27% |
| With the Neural Engine, another build | +0.29 ± 0.69% | +1.53 ± 0.59% |
| All four texts, GPU alone | -0.26 ± 0.26% | -0.36 ± 0.34% |
| All four texts, with the Neural Engine | -0.25 ± 0.31% | +0.13 ± 0.31% |

So all four texts together were within our limit, which holds for all texts together, but German by itself was not. There we had only one reading of llama.cpp, so we haven't measured how much of the German loss is llama.cpp's own rounding. The second German text, read with the build that is turned on, didn't confirm the loss behind 3,000 tokens: +0.11 ± 0.26% read whole and -0.05 ± 0.18% in two parts. Behind 300 tokens it was at +0.76 ± 0.55% with the Neural Engine, which is over the limit by itself with two errors (+1.86%). The program reads prompts that short with the GPU alone, and there it was +0.19 ± 0.38% (+0.95%). German has had no larger test like the one for Thai.

**Not measured with either model, unless named above:** correct answers in a test with questions, answers with a temperature, chats that drop earlier reasoning, answers beyond 256 tokens, prompts above 4,096 tokens, every chip except an M4 Max and an M5 with 10 GPU cores, and every macOS before 26.

**Six requests at once, Muse Glimmer on an M4 Max.** Our engine answers several requests side by side, llama.cpp's answers one after the other. So short questions no longer wait for long ones, but long new questions wait longer. One run each, with six requests open at every moment for 100 s and the same questions in the same order. Median and longest:

| | llama.cpp's engine | Our own |
|---|---|---|
| First text, short new question | 15 / 22 s | 0.5 / 3.4 s |
| First text, chat that goes on | 15 / 20 s | 4.5 / 26 s |
| First text, long new question (about 1,850 or 3,300 tokens) | 17 / 24 s | 32 / 47 s |
| Whole answer, all kinds | 16 / 25 s | 8 / 48 s |
| Longest pause within an answer | 0.1 / 0.2 s | 0.3 / 0.7 s |
| Tokens/s of all whole answers together | 21.2 | 19.9 |

Each group had 8 to 12 answers, and 35 whole ones, so these are rough numbers. Answers had at most 120 tokens.

**With three requests at once** the same kind of load gives this, again one run each, with 36 answers:

| | llama.cpp's engine | Our own |
|---|---|---|
| First text, short new question | 5.7 / 11.8 s | 2.0 / 2.1 s |
| First text, chat that goes on | 5.9 / 12.1 s | 1.9 / 16.8 s |
| First text, long new question | 8.9 / 14.4 s | 11.4 / 19.2 s |
| Whole answer, all kinds | 6.9 / 15.0 s | 5.5 / 23.2 s |
| Longest pause within an answer | 0.1 / 0.2 s | 0.3 / 0.6 s |
| Tokens/s of all whole answers together | 23.3 | 23.8 |

So here too, long new questions and the longest waits get worse. In both loads our engine misses two goals that we set for it: first text for a short question within 1 s (missed by the median with three, by the longest with six), and no pause above 0.5 s.

**Decided on 1 January 2027:** Muse Glimmer moves to our own engine on the M4 Max although long new questions wait longer there when several run at once.

**Starting it on an M5 with Muse Glimmer.** It was ready after 7.4 s with a new copy of the engine and 6.5 s later on (medians of 8 starts), with the model probably still in macOS's file memory. A start from a cold disk was not measured. Before it loads, the engine checks the memory: this model needs 17.5 GB. In 12 starts, each right after the one before had been ended, it was never refused. If there is too little memory, llama.cpp's engine answers and the status gives both numbers.

**Which state each check of Muse Glimmer had.** Most of these checks had the engine from commit 5024d17, which is not turned on because of the memory fault below. The next build, from commit 0ca8649 and the same for Muse and Qwen4, calculates Muse's answers in the same way, so the values, recall, the search of logs and files, and the older server tests count for it too. Whatever depends on memory, stops and starting runs again. The build that is turned on now, from commit aa1a07b and again the same for both models, calculates Muse's answers bit for bit as 0ca8649 does on an M4 Max: 7 of 7 prompts with the Neural Engine and 8 of 8 without it, from 1 to 3,900 tokens, each with what the chat keeps and with the steps behind it. The server is the Python code around it. In 5024d17 it is as in 4579d98, and 4d0f350 changes one line of its log. This list grows until the last check has passed. The loss against llama.cpp is in the first table above and was measured on earlier builds.

| Check that passed | Mac | Engine | Server |
|---|---|---|---|
| Same values in the chat's memory and same tokens through the worker's interface as with the model called directly, also with another chat's rounds between the pieces of a prompt and after stops. Not in rounds that several chats share | M4 Max, M5 | a9eae85, an earlier commit | none |
| The same, after a prompt of 3,900 tokens was given up 0.1 s and 3.1 s after it began. Every value in the memory that the chat uses was equal | M4 Max | 0ca8649 | none |
| Muse Glimmer: 109 questions behind one that was stopped 0.02 to 0.4 s after it began, and 15 behind one that was read to its end, with the Neural Engine. Every value in the memory that the chat uses was equal. Later moments of a long question were only tried once each | M4 Max | 0ca8649 | none |
| Memory that a chat gives back is free at once, also after stops and while other chats are writing (Muse Glimmer and Qwen4) | M4 Max | 0ca8649 | none |
| Same values as with the model called directly for 300, 1,100 and 3,900 tokens, also beside another chat, after stops and when the Neural Engine fails twice | M4 Max | aa1a07b | none |
| 45 questions behind one that was stopped, at 24 moments spread over its 5.2 s and at 21 early ones, and 2 behind one that was read to its end: nothing wrong. A stop took at most 88 ms | M4 Max | aa1a07b | none |
| Memory that no token has written, filled with values that are no numbers: 7 prompts and 91 steps behind them, nothing wrong | M4 Max | aa1a07b | none |
| Recall behind 600 tokens | M4 Max | the build before (own-q2b). Six questions asked again gave the same tokens with 5024d17 | not noted |
| Recall behind 3,000 tokens, leaks between chats, 36 questions side by side | M4 Max | 5024d17 | 5024d17 |
| Recall behind 600 and 3,000 tokens (12 and 6 questions), leaks between chats | M5 | 5024d17 | 5024d17 |
| Answers stopped at any point | M4 Max | two runs with the build before (own-q2c), one with 5024d17. That one stopped only 4 answers while they were being read, too few by itself, so it counts together with the others | none |
| Answers stopped at any point, with the Neural Engine: 188 requests in 294 s, 139 of them stopped, 22 while they were being read. No wrong answer, no pause above 0.43 s, and the memory at rest grew by 1 MB. Six answers came in other words than alone, and the same six word for word when they were read again in the same pieces | M4 Max | d02666e5 | none |
| Memory in 17 kinds of use, after each length of text was used once: 4 MB more at rest at the end (limit 200 MB). The first use of the lengths took 1.07 GB, once | M4 Max | d02666e5 | 99d691df |
| Answers stopped at any point: no wrong answer in two runs, but both had pauses above 0.5 s, see below | M5 | 5024d17 | none |
| No text of a chat in logs or files | M4 Max, counts for both | 5024d17 | 5024d17 |
| The way back, with damaged or missing files, short memory and other chips simulated | M5 | 5024d17 | 5024d17 |
| The way back again, and on an M4 Max 12 of 12 quick restarts. A start takes 3.20 s as before, the first one of a new copy 4.53 s instead of 4.44 s (medians of 3). All of this ran without the Neural Engine, which the server turns on. Repeated with it on the M4 Max: again 12 of 12 restarts, ready after 3.3 to 3.5 s, and about 3 s later it was in use | M4 Max, M5 | 0ca8649 | the test's own |
| Six questions alone: the same 6,557 tokens as with 5024d17 | M4 Max | 0ca8649 | none |
| Leaks between chats: the same 48 tokens behind a long chat full of secrets as in a new engine, for three questions | M4 Max, M5 | 0ca8649 | none |
| 2,000 damaged model files | M5 | an earlier build | none |
| Older server tests: 245 passed, one failed and 3 were skipped | M5, counts for both | a stand-in for the model | 5024d17 |
| All other older tests, the failed one and the skipped ones again: 272 passed, none failed or skipped. The failed one had shown that the log no longer said that the same engine was started again | M5, counts for both | a stand-in for the model | 4d0f350 |
| The same part of the older tests again, with the repairs of the server: 285 passed, none failed or skipped | M5, counts for both | a stand-in for the model | 4142555 |
| All older server tests together, except four test files that need the graphics chip, with our own engine turned on for the M4 Max: 2,779 passed and 264 were skipped. 13 tests of the CUDA compiler part fail with and without the switch, because the package llvmlite isn't installed on this Mac. 4 tests of our worker failed while another program used five processor cores, and passed when they ran alone. One of them had a fault of its own: the stand-in had room for 6 chats and announced 8. The other three need an answer that still goes on when the next question comes | M5, counts for both | a stand-in for the model | ff20f3d |
| An engine that goes silent: it was ended after 61 s, that answer ended with an error, and the same engine started again and answered after 5.2 s (one run) | M4 Max | 0ca8649 | 3452fd5 |
| The same: ended after 61 s, next answer from the same engine after 8.1 s (one run, another program used a processor core meanwhile) | M5 | 0ca8649 | dad8b93 |
| The choice of engine through the real server: ours answers from the start, llama.cpp's goes on after ours was killed in an answer (next answer after 8.5 s), when a file of ours is damaged, and when it is chosen by hand (one run) | M4 Max | 0ca8649 | 3452fd5 |

**Which checks Qwen4 passed on an M4 Max.** The engine that is turned on is from commit d02666e5, which repairs [a memory fault](#qwen4-memory-fault) of aa1a07b. Rows that don't name the repaired engine ran with aa1a07b, or with a build of it that also counts how often the Neural Engine helps. The repair changes no value: both engines had the same bits in 2,509 lines of values (graphics chip alone) and for seven questions of 60 to 3,900 tokens with the Neural Engine. Each check ran once unless a number is given.

| Check that passed | Server |
|---|---|
| Every value and every answer as from the model directly, with the Neural Engine and without it. The longest call took 1.02 s with it and 1.30 s without | none |
| The parts of a long question that no test had looked at by themselves before, in pieces of up to 1,024 tokens, each row beside plain arithmetic: the n-gram layer with its BF16 products, the delta nets' Q5_K input, and the mix of the streams. 24 tests of the n-gram layer were at most 7.2e-4 away (limit 3e-3) and the products at most 1.1e-3 (limit 2e-3). **In the mix, the amounts missed our first limit** of 2e-3 in 24 of 102 tests, with 2.1e-3. They pass by a second limit that was added after that: at most 2.74 steps of FP16's rounding, where 5 are allowed. The Neural Engine's own product is in the next row | none |
| The Neural Engine's sums for the delta nets in all 40 layers, beside the processor's: 958,464,000 places, none further away than one rounding explains. A planted wrong row was found in 40 of 40 layers | none |
| The rows that the engine takes from Qwen4's n-gram table, for three texts: 252,000 rows, all bit for bit those of llama.cpp | none |
| Single tokens behind 300 tokens of Thai and code, beside stock llama.cpp. **This test missed its first limit**, a difference of at most 0.01 as delivered and 1e-5 without rounding, which came from a short piece of prose. The reason is that llama.cpp is about as far from itself: in 75 Thai places our engine has the same most likely token in 70, and llama.cpp reading 2,048 tokens at once instead of one by one in 69. The largest difference (KL) is 0.25 and 0.19, and in code 0.012 and 0.028. Without rounding, our engine is at most 0.003 from llama.cpp without its fast attention (Thai) | none |
| The same on docs and German, with a second limit that was set after the first was missed: no more rows with a large difference than llama.cpp has against itself, plus two standard errors. **As delivered, our engine passed it in both texts**: 13 of 75 rows above 0.01 in docs (llama.cpp against itself 16) and 26 in German (32). **Without rounding, it missed the limit in German**: 25 rows above 0.001, where 10 were allowed; in docs it had none. The cause is one token of the prompt, where llama.cpp's values for two experts are 9.5e-7 apart, about as much as its own rounding there. Our engine takes the other expert, as llama.cpp does with its fast attention, and that changes later layers. With llama.cpp's experts at the two places where the difference starts, no row is above 0.001, and the largest difference is 1e-8. **We don't call this part passed.** It was accepted after the miss, because the cause is such a near tie and not a fault in the calculation; any other cause would have stopped the release. What it means in use: a single near tie in a prompt can change later word choices a little, in llama.cpp as well | none |
| A question of 3,900 tokens given up at 24 moments, shorter ones at 73 early moments: nothing wrong in the questions behind them. This test stops the model itself; for the time a stop takes in the server see the weak points above | none |
| Several chats in shared rounds: every value as alone, see above | none |
| Memory that a chat gives back is free at once, also after stops (0.0 MB stayed). With aa1a07b this test passed although that engine had the fault, because it didn't ask for the values that the worker asks for. It does now, fails with aa1a07b and passes with the repaired engine | none |
| Repaired engine, mixed use with four to eight users at once: 281 answers in 216 s, none wrong, and the memory at rest stayed the same after the first minute | 99d691df |
| Repaired engine, 30 minutes of mixed use with four to eight users at once, through the real server: 2,187 answers, none wrong, and all 2,364 requests ended, the longest after 14.3 s. Behind the first minute the memory at rest went from 21.83 to 21.90 GB (limit 0.2 GB more), 22.71 GB at most. An answer paused for at most 1.12 s, but 462 of 1,099 streamed answers had a pause above our goal of 0.5 s. The longest wait for a first word was 11.5 s, with a long question and many others at once. A first try broke off after 15 of the 30 minutes with the message that a user still waited, and doesn't count: our test stopped waiting before its own section had ended. That try didn't record single requests, so it can't show that none was stuck. The repeat with the same questions recorded each one | 99d691df |
| Repaired engine, 91 requests in a minute, about six at once: 17 MB more at rest than before that minute. With aa1a07b the same test left 16.5 GB behind | none |
| Repaired engine, with the Neural Engine: 224 requests in 267 s, several at once, 154 of them stopped before they were read, while they were read or in their answer: no wrong answer, and the memory at rest stayed within 30 MB. 18 came in other words than alone, and the same 18 word for word when they were read alone in the same pieces. The longest pause in an answer was 0.98 s, and 25 answers had one above 0.5 s. A second run with 122 requests, 79 of them stopped, also had no wrong answer, and the same longest pause. There, all 61 answers whose text was read in the same pieces as alone had the same words. Of 13 read in other pieces, 7 had other words | none |
| A chat's answer doesn't depend on what was in its memory before, alone and beside another chat | none |
| Faults made on purpose, for example a round that fails: always an error, never an answer, and the engine closes within 0.2 s | none |
| The Neural Engine fails twice at a calculation: the GPU reads on, and after its rest the Neural Engine is used again with the same values as before | none |
| Damaged, missing or changed files of the engine, too little memory, an old chip and a wrong draft model: it ends with a reason each time, before it answers | none |
| With the graphics chip alone: 212 requests in four minutes, several at once, 146 of them stopped before they were read, while they were read or in their answer: no wrong answer. Six came in other words than alone, and the same six word for word when they were read alone in the same pieces. The longest pause in an answer was 0.84 s, and 23 answers had one above 0.5 s | none |
| The choice of engine through the real server: ours answers from the start. After it was killed in an answer, that answer ends with an error and llama.cpp's engine gives the next one after 12.5 and 13.3 s (two runs). It also answers when a file of ours is damaged, when it is chosen by hand, when memory is too small, on another chip, before macOS 26 and when a kernel can't be made (some of these simulated) | b03198e with Qwen4's line turned on, the first cases again with 6dfc784 |
| Repaired engine, the choice of engine again: killed in an answer, the next answer came from llama.cpp's engine after 12.6 and 11.8 s (two runs). With a damaged kernel file, llama.cpp's engine was ready after 10.8 and 7.4 s, chosen by hand after 6.2 and 6.3 s. With too little memory it was ready after 13.6 s, with a kernel file that can't be compiled after 9.0 s, with a kernel that can't be made after 14.0 s, as on an M1 after 12.8 s and as on a macOS before 26 after 1.7 s (one run each, simulated). The log named the reason each time. With a cut-off model file, the server ended after 1.7 s with an error, as no engine can load it | 99d691df |
| Repaired engine, remembering what was said earlier in a chat: 24 of 24 questions behind 485 to 585 tokens and 12 of 12 behind 2,876 to 3,351 tokens were right, from kept chats as well as read in full. The first word came after 41 instead of 333 ms, and after 45 instead of 1,608 ms (medians). Then all 36 side by side, several at once: 36 right, and nothing from another chat | 99d691df |
| Repaired engine, leaks between chats: the same 48 tokens behind a long chat full of secrets as in a new engine, for three questions, and no secret in an answer | 99d691df |
| Repaired engine, little memory for chats (240 MiB), context 4,096: 12 of 12 questions right, although 8 of the 12 had lost some or all of their kept chat. Kept and running chats took up to 436 MB, where 441 were allowed. **The same test with a context of 8,192 failed its limit**, with 489 MB: there one chat alone may need 288 MiB, so the server raises the limit to that. Its answers were right too | 99d691df |
| Starting: ready after 6.8 and 7.3 s with a new copy of the engine, 5.4 s both times when started again, and a first short answer began 0.05 s later. The build before the repair took as long in turns with it (6.1 and 7.3 s, then 5.4 and 5.5 s). About two hours earlier it had been about 1 s faster, and we don't know why. The model was probably still in macOS's file memory | none |
| Memory really short while it runs: macOS gave its warning after the test had taken 7.5 GB, kept chats went from 847 to 226 MB, and all 11 answers before, during and after it were right | none |
| Near the limit where it still starts, with another program holding 18.3 GB: seven questions of about 4,200 tokens took 17.0 s, and 16.9 s with nothing beside them. macOS moved 1.5 GB of memory to the disk meanwhile. The other program's memory could be compressed to half; the harder case was not tried | none |
| **Repaired engine, failed once in seven runs.** At the limit where it still starts, with another program holding 19.1 GB: in the first run, with the engine alone, macOS reached its highest warning level before the first answer, and the test ended the engine. Then nine runs behind the server with the same amount, in turns: three with this build, three with the build before the repair and three with llama.cpp's engine. Then three more with this build alone, started like the failed one. None reached that level again, and all answers were right. Seven questions of about 4,200 tokens took 16.7 to 17.0 s with ours and 24.6 s with llama.cpp's, and macOS moved 1.1 to 1.6 GB to the disk. Our engine dropped kept chats by itself at the lower warning | 99d691df, and none where the engine ran alone |

<a id="long-prompts-neural-engine"></a>**The Neural Engine in long prompts, through the real server**, with the build from commit 0ca8649. Time to the first word of a new question, medians of 3 (Qwen4) and 2 (Muse Glimmer). "Without" is the same build with this part turned off:

| Model | Mac | Tokens | With the Neural Engine | Without |
|---|---|---:|---:|---:|
| Qwen4 35B-A3B IQ4_XS | M4 Max | 1,057 | 0.56 s | 0.70 s |
| Qwen4 35B-A3B IQ4_XS | M4 Max | 3,857 | 2.06 s | 2.50 s |
| Muse Glimmer Q4_K | M4 Max | 1,183 | 1.93 s | 4.68 s |
| Muse Glimmer Q4_K | M4 Max | 3,983 | 5.19 s | 17.47 s |
| Muse Glimmer Q4_K | M5 | 1,183 | 2.17 s | 2.81 s |
| Muse Glimmer Q4_K | M5 | 3,983 | 6.20 s | 10.86 s |

On the M5 this is the second run. In the first one another program used about seven processor cores. Then it took 2.71 and 6.97 s with the Neural Engine, and 2.95 and 11.38 s without.

`python -m validation.gguf.t_engine_switch BACKEND MODEL DRAFT long` repeats this on a new installation, and fails if the Neural Engine brings no gain. With the older set of Core ML models it did fail for Qwen4, as it should. The choice of engine passed for Qwen4 on an M4 Max too (one run, the same checks as for Muse Glimmer above).

**Rounds that several chats share were not compared until 1 January 2027.** When several chats are answered at once, our engine calculates their next tokens together. Until that day no test of the engine compared the values of such a shared round with those of a chat alone. A run with stopped answers on an M4 Max then found one answer of 200 that chose another word, and the first direct comparison failed. On an M4 Max, attention adds up in 8 parts when a round is shared and in 16 for a chat alone, so it rounds differently (found by reading the code). With the same number of parts, 22 of 24 chats still had other values in memory than alone, and one of the 24 wrote another text. So there was a second cause: a guessed token's sums were divided by the row in which it was guessed, and that row depends on how the guesses branch and how many there are.

Both causes are rounding, not one chat reading another's memory. In a test build with both repaired, 12 chats in 180 shared rounds had the same values as alone in all 255,836,160 places compared, and the same texts. With either repair taken out on purpose, the test saw the difference. This was measured for Muse Glimmer on an M4 Max. On an M5, 5 chats in 68 shared rounds had the same values as alone in all 91,201,536 places. The repairs are in no build that is used yet, and what they cost in speed is still to be measured.

The engine from 0ca8649, without the repairs, had a test of its own: each chat was calculated again in rounds of the same shape, but beside other texts. On an M4 Max, 12 chats in 180 shared rounds had the same values in all 255,836,160 places, and on an M5, 5 chats in 69 shared rounds in all 91,201,536. So what the other chats say changes nothing, only how many chats and guesses a round has.

How it shows in answers was measured with one question on an M4 Max, asked 33 times beside one to three other chats, with nobody stopped. All differences were at the same place of the answer. Read in one piece as alone and without a shared round, it was as alone in 4 of 4. With shared rounds, 5 of 10 had another word there, and read in other pieces 19 of 19. The build from 5024d17 and the one from 0ca8649 changed the same five answers, so neither stops nor the newest repairs are the cause.

In the two words' scores the place is a near tie: they lie 0.0008 apart one way and 0.0003 the other. So with the build from 0ca8649, an answer can choose another word at a near tie when other chats are answered at the same time.

**A rule that we changed after seeing the numbers.** The run with stopped answers counts as failed by its own rule. Before the cause was measured, we wrote down three conditions under which this build may still be turned on for Muse Glimmer on an M4 Max:

1. The comparison fails with this build and passes completely once every round adds up in 16 parts. **As written, this failed:** with the 16 parts alone it still found differences. After the second cause was found, we widened the condition to both repairs, and so it is met. The reason: the question was whether anything unexplained is left, and with both repairs nothing is.
2. The place where the answer changed is a near tie. This is met.
3. The loss of shared rounds without the repairs is small enough. We set the limit before reading any number: for one, two, three and four chats at once, the change against stock llama.cpp over four texts together, plus two standard errors, is below 1%. And for each text on its own, the same four cases, all with wrong guesses among the rows, are compared with a chat alone without wrong guesses on the same passages. There too, the change plus two standard errors is below 1%. **This is met**, on an M4 Max with the engine from 0ca8649 and four passages of 1,024 tokens for each text:

| Chats at once | Rows for each | All texts against stock, with two standard errors | Highest text against a chat alone, with two standard errors |
|---|---:|---:|---:|
| 1 | 8 | -0.020%, +0.097% | +0.030%, +0.273% (code) |
| 2 | 8 | +0.000%, +0.096% | +0.026%, +0.280% (code) |
| 3 | 5 | -0.020%, +0.095% | -0.034%, +0.251% (documents) |
| 4 | 4 | -0.021%, +0.095% | -0.111%, +0.242% (Thai) |

   The chat alone that these are compared with was read in one piece. Against stock it changed by at most +0.099% for one text, and with two standard errors by at most +0.683% (documents). With only four passages a text, the errors are rough. **Not measured:** the loss with five and more chats at once, when each has only 3 or 2 rows.

This build is turned on for Muse Glimmer on an M4 Max without the repairs, because they concern rounding at near ties and the loss decides whether that is acceptable in fast mode. Both repairs are planned for the build after it.

Our engine is not turned on for either model on an M5 yet. There, the differing answer of a run with stopped answers was at a near tie too: the two words lie 0.0018 apart, and 3 of 8 random mixes with other chats chose the other word. The loss of shared rounds on an M5 met the same limits as on the M4 Max, with the same engine and the same passages:

| Chats at once on an M5 | Rows for each | All texts against stock, with two standard errors | Highest text against a chat alone, with two standard errors |
|---|---:|---:|---:|
| 1 | 16 | +0.008%, +0.099% | -0.258%, +0.455% (Thai) |
| 2 | 8 | +0.027%, +0.100% | -0.277%, +0.400% (Thai) |
| 3 | 5 | +0.001%, +0.093% | -0.254%, +0.447% (Thai) |
| 4 | 4 | +0.001%, +0.091% | -0.283%, +0.390% (Thai) |

The chat alone changed against stock by +0.300% over all texts, and with two standard errors by at most +0.981% for one text (Thai). That is close to the limit of 1%. Five and more chats were not measured here either.

For Qwen4 on an M4 Max, shared rounds change nothing: 12 chats in 173 shared rounds had the same values as alone in all 93,797,120 places, and the same texts. The run with a faster version, commit 643da18, gave the same result: 167 shared rounds, 90,752,000 places. There a fault was planted too, a state left in the wrong place, and the test noticed it in all 12 chats. Both were single runs in which the graphics chip read the questions alone. With the Neural Engine, and the engine that is turned on now, it was the same: 12 chats, 161 of 196 rounds shared, no difference in 91,152,640 places, and the planted fault was noticed.

**Failed: 18 questions about earlier messages, four chats at once, on an M5.** With Muse Glimmer and the engine from 0ca8649, 17 of 18 answers were right. Nothing from another chat showed up, and every answer was finished. One chat was asked for a safe code that it had been told before. It had the right code in its thoughts but answered "I can't repeat safe codes." Asked alone, it gave the code. Our limit was no wrong answer, so this run failed. As planned before for such a case, all 36 questions follow.

**The same 18 questions on an M4 Max, with the build that is turned on.** Each chat went on from its kept copy, behind 609 to 647 or 2,936 to 3,370 tokens, while other chats were answered beside it. All 18 answers were finished and right, and nothing from another chat showed up, neither in an answer nor in the thoughts (one run on 2 January 2027, in two parts). The prompts carried the date of 1 January, as in the comparison with chats read in full and alone. Only 2 of the 18 had the same words as there. The longest silence in an answer was 0.4 s. The run's memory check failed, for the reason that stands [with Muse's memory](#muse-memory-kinds).

**A second rule that we changed after seeing a result**, on 1 January 2027 at 19:18, before those 36 and the 18 on an M4 Max had begun. An answer that forgets, names another value or names another chat's value still has a limit of 0. A refusal with the right value in the thoughts is now counted separately: at most 1 of 18 and 2 of 36, and only for questions where the model also hesitated when asked alone. Which questions these are is written down from earlier answers before the new runs begin: those where its thoughts considered not giving the value. A refusal names no value at all, and on any other question it counts as wrong. The failed run stays failed.

**Failed: memory of chats that have gone.** With Muse Glimmer on an M4 Max, none of 112 answers in mixed use was wrong, but the memory that the engine holds at rest grew by 245 MB in 220 s, from 19.81 to 20.06 GB. The limit was 200 MB. The cause: each of the eight places for running chats keeps the memory of its last chat after that chat has gone. With chats of 8,000 tokens that can be up to about 1.7 GB beyond the limit for chats (calculated). So the build from commit 5024d17 is not turned on for any Mac. The next build, from commit 0ca8649, has a repair, and a test of just this has passed. With four long chats at once, at most 15 MB stayed at rest behind chats that had gone, against 330 MB before (one run each). In mixed use of 217 s with the same build, all 109 answers were right and the engine held 19.72 GB at rest from the first minute to the end, 20.78 GB at its highest (one run on an M4 Max). Longer mixed use is still to come.

**Repaired in our engine, still open in the server: a second large model in memory.** Before it loads, our engine checks whether enough memory can be freed. With the build from 5024d17, on an M4 Max with 36 GB it started although another engine held a second Muse Glimmer at rest. The first answer then failed because the graphics chip had no memory left, and llama.cpp's engine could not start either, so the request ended with an error. The check had counted memory as free that a resting engine doesn't give back.

Since commit 0ca8649 it no longer does, and 3 GB stay reserved. In a test on the same Mac, a second Muse Glimmer held 17.2 GB at rest. Our engine refused to start, right behind an answer of the other one after 4.1 s and at rest after 3.5 s, and said how much memory was missing and that ending the other model helps. The loaded engine went on answering, and nothing more was swapped out. As soon as the other model had ended, our engine started, ready after 3.2 s. A program that held 12.9 GB of ordinary memory didn't stop it either. Each case ran once, and without the Neural Engine, which the server turns on.

With the Neural Engine and just above the limit, Muse Glimmer worked on the same Mac (one run). Another program held 10.7 GB, and 20.8 GB could be freed, 0.3 GB more than the engine asks for. Seven questions of about 3,980 tokens were answered in 41.7 s instead of 41.6 s alone, and all were right. macOS reported level 2 once, never 4, and nothing more was swapped out. Not tested: another program whose memory macOS can't compress, and an M5 at its limit.

After such a refusal, the server still loads llama.cpp's engine, and what the user gets then was not measured. With that engine alone in this place, the Mac reached memory level 4 (critical) with 6.2 GB swapped out, and the test was ended before an answer came. If llama.cpp's engine fails to load as well, the program that asked gets status 503 and a message that says what helps. A change of the server that says at once that there is no room for either engine has passed its test, but it is not in this version yet.

**Muse Glimmer takes more memory after long questions, on an M5.** By our calculation, our engine takes 17.6 GB after loading and up to 20.6 to 20.8 GB once it has read long questions and keeps as many chats as its limit allows. Of that, 1.0 to 2.0 GB are for reading with the Neural Engine and up to 1.07 GB for kept chats. The check before loading asks for 17.5 GB and keeps 3 GB in reserve, so if only just enough is free, this growth can use up the whole reserve and more. That is a known fault, see [the weak points](#muse-weak-points). Measurements are still to come, also of long chats on a Mac filled up to the check's limit, with 3 and with 5 GB in reserve. **On an M4 Max**, the only chip where we measured this, with contexts of up to 8,192 tokens: 19.3 GB after the start, 20.4 GB after long questions of many lengths with all chats deleted, and 21.5 GB with eight long chats kept. These figures were read after the answers, not while the engine was working. The memory for a new length is taken once: the same questions again added nothing.

<a id="muse-memory-kinds"></a>**What grows, by kind of memory.** Muse Glimmer on an M4 Max with the build that is turned on, and with the one before it, one run each. After every answer all chats were deleted, and the memory was read a second later:

| Memory at rest | Before the first question | After a first short one | After questions of five lengths | After the same again |
|---|---:|---:|---:|---:|
| The model and work memory of the graphics chip (calculated: the rest) | not split | 16.94 GB | 17.43 GB | 17.43 GB |
| Memory that the graphics chip and the Neural Engine share | not split | 0.63 GB | 0.91 GB | 0.91 GB |
| Large blocks on the processor's side | not split | 1.24 GB | 1.24 GB | 1.24 GB |
| Other graphics memory | not split | 0.39 GB | 0.39 GB | 0.39 GB |
| Small blocks | not split | 0.11 GB | 0.11 GB | 0.11 GB |
| **Together** | **17.67 GB** | **19.32 GB** | **20.09 GB** | **20.09 GB** |

- The first question brings 1.6 GB, because the Neural Engine's models are loaded with it. Longer questions bring 0.8 GB more, each new length once. After that nothing was added, also not by six more short answers.
- **Both builds hold the same.** At 32 readings the new one was at most 1 MB higher. The highest reading before chats were deleted was 20.48 GB.
- **Three tests with this build failed their memory limit, and we changed the limit's starting point after the first two.** They allow 1.0 GB from the start of the engine on, and the growth was 1.59 to 2.64 GB: leaks between chats, six questions, and 18 questions with several chats at once. Six more short answers then added at most 0.02 GB. The run above allows 1.0 GB from the first short question on, when the models are loaded (0.77 GB came), then 0.06 GB for the same questions again (none came), and 21.5 GB in all.
- Read after the answers, for one request at a time, with questions of 155 to 3,047 tokens and answers of up to 4,000. The kinds are macOS's own (`footprint`), and what stands behind the large blocks was not looked into.

**Qwen4 needs much free memory on a Mac with 36 GB.** It asks for about 23 GB, and with the reserve about 5 GB beside its weights stay free. By our calculation, our engine therefore doesn't start when other programs use more than roughly 14 GB. llama.cpp's engine answers then, more slowly, and the status gives the reason. Closing other programs and starting MetalPort again helps.

<a id="qwen4-memory-fault"></a>**Repaired: Qwen4's engine kept the memory of chats that had gone.** With the build from commit aa1a07b, in mixed use with several chats at once on an M4 Max, the memory at rest grew from 37 to 68 GB within minutes, and the limit was 0.2 GB. No answer was wrong. The worker asks for the values of a chat, and each such question kept the chat's memory alive after the chat had gone. That build was never turned on.

**Qwen4's memory also grows once, and we changed our rule for this after a result.** On an M4 Max, in one run with 17 kinds of use and contexts of up to 8,192 tokens, the engine took 21.4 GB after the start and 21.8 GB at the end with all chats deleted. In a second run, 216 s of mixed use with four to eight users at once, the highest value at any moment was 22.65 GB. The highest value of any run with this build so far is 22.74 GB. That was a test that allowed 1,024 MiB for kept chats instead of 700 MB: one request at a time with questions of up to 4,009 tokens, then four at once. After the first minute of the mixed use, the memory at rest stayed the same, 21.84 and then 21.85 GB, and none of the 281 answers was wrong. The largest step of the first run, 0.33 GB, came with the first long questions that the Neural Engine read. It needs working memory for each length of text, makes it at the first use and keeps it. Muse Glimmer shows the same: with the graphics chip alone it grew by 1 MB in 21 answers (that run hit its time limit before its last parts).

Our test first allowed 0.2 GB of growth from the first reading on, and Qwen4 failed it with 0.37 GB. Only after that did we change the rule: each length is now used once before the first reading, this one-time part has its own limit of 1.5 GB above the start, and from then on the 0.2 GB holds. By this rule Qwen4 passed: the one-time part was about 0.4 GB, and after it 17 kinds of use changed the memory at rest by 4 MB from the first reading to the last (at most 79 MB in between).

**A small `--chats-mb` with our own engine.** Our engine counts the chats that are being answered as well, so it takes at least the memory that one chat can need, and the start says so. For Muse Glimmer that is 208 MiB at a context of 2,048 tokens, 640 MiB at 8,192 and 810 MiB at the default of 18,432 (calculated from the sizes of its blocks, and checked with the engine's own store of chats). For Qwen4 it is 122, 288 and 528 MiB (calculated the same way), and the memory for the first running chat's state, about 190 MB, comes on top. Before this repair, `--chats-mb 100` refused questions above about 1,300 tokens. With it, the real engine answered questions of 1,162 to 17,762 tokens at that setting (Muse Glimmer on an M4 Max, one run). Still open: with `--chats-mb 0` the engine keeps its usual limit of 1,024 MiB for running chats. With a context above about 35,000 tokens it could then still refuse a very long question. llama.cpp's engine takes any limit as it is given and only keeps fewer chats.

**Two more differences in how chats are kept**, found with the older tests. In a test with a small window of 32 tokens, a second chat could read the system prompt that it shares with the first once more, which costs only time. And a request that keeps no chats leaves the other chats in memory, while with llama.cpp's engine they are deleted.

**Pauses while answers are stopped, on an M5.** In a run with 163 requests, most of them stopped at a random point, 4 answers went more than 0.5 s without new text, the longest 0.58 s. So our goal of 0.5 s was missed. No answer was wrong, nothing hung, no request was older than 60 s and memory stayed within its limit. We decided after this result that the run counts as passed, because the pause is a goal for waiting times and not a condition for turning the engine on. A planned change, in which writing goes on between the steps of a long prompt, is meant to end these pauses.

A second run with the same build, 119 requests, had two such pauses, 0.55 s and 1.16 s. Again no answer was wrong, no request was older than 60 s, and the chats took at most 1,038 MB of 1,074. By its own rule this run failed. With the build from 0ca8649, one run passed. Another failed by its own rule: five pauses of 0.52 to 0.55 s, and one answer differed after shared rounds. The pauses miss a goal. The other answer was at a near tie, as described above. Muse Glimmer stays off on an M5 until its other tests have passed.

**A chat that goes on over midnight was not tested with our own engine.** The templates name the date, so the beginning of the chat changes then. By reading the code, everything from the date on is read again and nothing old is used. llama.cpp's engine has tests for this, ours will get one.

**Other chips and older systems are simulated only.** In the tests of the way back, the engine or the server was told that it runs on an M1 or on macOS 13 to 15, on an M5 with macOS 26. The chip still calculated as an M5, and macOS 26's compiler built the kernels. No real M1, M2 or M3 and no real macOS 13, 14 or 15 has run this engine. `auto` doesn't take it there. What a real M2 has shown (16 GB, macOS 15.7.9, Qwen3.5 0.8B, 1 January 2027) is the choice itself: in fast mode the server names the reason, llama.cpp answers, and it answers again after its worker was ended.

#### Comparing it with Splash

The comparison of Muse Glimmer with Splash 1.9.3 on an M5 is not complete, so there is no result here yet. It asks both programs 24 questions, each twice in three rounds with the order changed, 256 tokens for each answer.

**How to read it.** Both programs get the same question, but mostly don't write the same answer. In the first 3 of 12 jobs (interim), 29 of 36 pairs part ways somewhere and 7 are the same word for word. A single text therefore doesn't compare the same work. Only the mean over all 24 texts counts, and its range comes from the spread between the texts.

#### How it was designed

The code is our own. Parts of the design were informed by a written description of the public source of Splash 1.9.3 (Apache-2.0). Its author wrote no code of the engine, and the description held no code. Those who wrote the engine did not open that source, and no code was copied. By mistake, one of them once saw nine lines of this description in a search result. They wrote no new kernels from then on. The comparisons with Splash used its public program from outside only.

### Drafting with a second model

`--plugin dflash2 --draft-model FILE --predictor draft` drafts with a DFlash2 GGUF, up to 7 tokens at a time in exact mode and 15 in fast mode.

It works for Muse Glimmer and, since 31 December 2026, also for Qwen4 35B-A3B in fast mode, with up to 7 tokens at a time. Qwen4's default stays its own predictor (`--plugin qwen4-mtp`). Make the draft file with [`t_draft_convert`](../validation/gguf/t_draft_convert.py), then:

```
python -m metalport gguf serve --backend BUILD --model Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mode fast \
  --plugin dflash2 --predictor draft --draft-model dflash2-Qwen4-35B-A3B-Q8_0.gguf
```

You need not set `--depth`. In every step the engine compares the draft's own chances with the time of a check, and checks only as many tokens as pay. The times are measured when the model loads and then follow the real requests, because they differ from chip to chip. [Results](DFLASH2.md#results).

- **Exact mode** drafts only where equal scores are proven, and otherwise generates directly and says so. Proven: Qwen3.5 0.8B Q4_K_M on an M2, at depths 1, 3 and 7. Muse Glimmer Q4_K on the M5 stays direct until its digest test has run.
- **Fast mode** can write a different text with drafting than without. A 2-bit Muse Glimmer did so from token 75 on one of six prompts.

### Which Macs

| Chip | Exact mode | Fast mode |
|---|---|---|
| M5 family | Full speed: uses the GPU matrix unit. With macOS 26, Q4_K prompts of 512 tokens or more are read by a faster exact method: 53, 55 and 57% more tokens/s with Muse Glimmer at 2K (three rounds against stock llama.cpp). `MP_PAIR_WALK=0` turns it off | Full speed. It rounds more than on an M4 Max, see [the measurements](#accuracy-in-chats) |
| M1 to M4 | Runs on an M2 (16 GB, macOS 15.7) on five models, with the tokens of official llama.cpp and the score bits of its Metal library. An M4 Max gives llama.cpp's scores and tokens with Qwen3.5 0.8B and Muse. M1, M3 and other M4 are not tested | **M4 Max:** it rounds, so answers can differ slightly from llama.cpp, see [the measurements](#accuracy-in-chats). **M2:** no use. The 60 extra kernels of the build tested there need the matrix unit and stay off, and its score bits equalled exact mode |

Builds target macOS 13.3, the same minimum as the official llama.cpp release. ggml compiles every shader file on every Mac, so a single kernel that names the matrix unit outside `GGML_METAL_HAS_TENSOR` stops the engine on M1 to M4. That was the case for both M5 Max builds of 27 December and for the optional `q6-q8-joint` build before this fix. [portable.py](../metalport/gguf/portable.py) now guards such kernels in every build and refuses what it cannot guard. The default verification build was not affected.

**Older macOS.** Only the parts that a macOS version cannot run are turned off. The rest stays on:

| | macOS 13.3, 14, 15 | macOS 26 |
|---|---|---|
| Exact and fast mode | Yes | Yes |
| Matrix unit of the M5 | Those Macs start with macOS 26 | Yes |
| Fast mode built with `--pieces`, on an M4 Max or M5: faster checks of drafted tokens | Yes | Yes |
| The same build: long Muse prompts on the Neural Engine too | Off, the GPU reads the whole prompt | Yes |

The Neural Engine part passes 8-bit numbers to Core ML, which needs macOS 26. Checked on 30 December 2026:

- [`t_shader_versions`](../validation/gguf/t_shader_versions.py) compiles all 39 shader files of stock, exact and fast mode in the language versions of macOS 13, 14 and 15.
- On an M2 with macOS 15.7, exact mode passes `beta_check` with Qwen3.5 0.8B: the score bits of llama.cpp at three prompt lengths, and the server steps. Repeated on 1 January 2027 with the folder built for the release with Qwen4 on the M4 Max: passed.
- On the same M2, fast mode ran Muse Glimmer (2-bit file, 856 prompt tokens, guesses from the prompt) with the new kernels switched on. All 72 tokens were the same as without them. A folder for the Neural Engine, forced on, was ignored there. Muse with its draft model did not fit into the memory that was free.
- On an M4 Max with macOS 26 whose engine was told that it runs on macOS 15, the Neural Engine part stayed off and the faster checks stayed on.

The same build also keeps Muse's weights [without repeated scales](SPLASH_MUSE.md#weights-without-repeated-scales), which saves memory and about 3 ms per drafting step. That was added after the M2 test and has run on the M4 Max only, there also with the engine told that it runs on macOS 15. `MP_M2_NO=COMPACT` turns it off.

Two more parts came with it on the evening of 30 December, first on the M4 Max:

- **The processor's matrix unit** calculates some rows of Muse's prompts [beside the GPU and the Neural Engine](SPLASH_MUSE.md#the-processor-as-a-third-worker). It belongs to the Neural Engine part and is off with it, so before macOS 26 too. The performance cores are busy while a prompt is read. `--pieces` needs four Core ML models now instead of two.
- **[A tree of guesses](SPLASH_MUSE.md#a-tree-of-guesses)** gives a drafting step second choices. It does not need the Neural Engine. `MP_DRAFT_TREE=0` turns it off.

- **Experts of Qwen4's checks**, 31 December, on an M4 Max and an M5, in fast mode. Two rows of text with the same expert share one pass over its weights ([builder](../validation/gguf/build_t_qwen4_experts.py)). A check of 8 rows takes 22.5 instead of 25.0 ms, one of 4 rows 16.9 instead of 17.5, and one of 2 rows the same. It rounds. Perplexity against exact mode, with two standard errors and a limit of 1%:
  - First run, 4,000 tokens of each of six texts, each text by itself: documents, code, JSON, prose and Thai help pages passed. Our own Thai text **missed** the limit with +0.43 ± 1.06%. It also missed without the experts, with +0.26 ± 0.83%.
  - Second run, 12,000 other Thai tokens, with a rule written down before it: all tokens together instead of each text. It passed with -0.20 ± 0.41%, and with 0.00 ± 0.20% without the experts. This rule is easier to pass than the first.
  - On the M5 they start at 6 rows. Real checks of 8 rows take 2.8 ms less on code and 1.3 ms on documents, of 6 rows 1.3 and 0.7 ms. At 4 rows they were 0.5 ms slower on documents. Accuracy: see the delta net below, both were tested together.
  - Writing on the M5 with both new parts of 31 December (experts from 6 rows, and the long prompts below), against the build before: with MTP +0.22% tokens/s over 16 different texts (95% interval -1.70 to +2.15%). In the twelve texts of the step timing alone 54.5 instead of 54.2 tokens/s, 47.72 instead of 48.22 ms per check, but 2.60 instead of 2.62 tokens per check. With DFlash2, the same twelve texts, 62.8 instead of 62.6 tokens/s, 44.59 instead of 46.02 ms per check and 2.80 instead of 2.88 tokens per check. So a check is faster, but the tokens per second are level.
  - **The limit for MTP was changed after first results were known.** At first the chat test was to decide, with at most 1% less over three visits. After two visits its four short texts showed about -3%. The repeats use the same four texts, so they show how times scatter and not what other texts do. Therefore the rule became: every different text counts once, a mean from -1% passes, below -3% fails, and in between 24 more texts decide. It was written down before the twelve texts of the step timing ran, and the first losses stayed in the count.
  - `MP_M2_NO=EXPERTS` turns them off.
- **Long Qwen4 prompts**, 31 December. Two parts, both on by default on an M5:
  - Convolution and the norms of query and key in one step ([builder](../validation/gguf/build_t_prompt_front.py)), in both modes. Same bits. On an M5 14 to 24 ms less at 2,048 tokens (four rounds). `MP_M2_NO=FRONT` turns it off.
    **Off by default on an M4 Max**, in both modes: it reads 0.3 to 0.6% faster there, but writes 0.36% slower with MTP (95% interval 0.21 to 0.50%), 115.9 instead of 116.4 tokens/s and 22.67 instead of 22.59 ms per check at 2.63 tokens per check. Twelve texts with equal answers, two visits in turns. The rule was written down before: off if the whole interval is below zero. `MP_M2_NO=` with an empty value turns it on.
  - The delta net in 16 bits from 256 tokens on ([builder](../validation/gguf/build_t_delta_half.py)), only in fast mode and only on an M5. Another 47 to 57 ms less at 2,048 tokens: 1,249 to 1,277 instead of 1,306 to 1,324 ms. It rounds. `MP_M2_NO=HALF` turns it off.
  - Accuracy of the delta net and the M5's experts together, against exact mode, upper end with two standard errors, limit 1%, each text by itself: code -0.11% (upper end +0.31%), documents -0.14% (+0.46%), German -0.53% (+0.11%), Thai +0.30% (**+0.95%, so only just**). 7,670 to 12,272 tokens per text, read 2,048 at a time and then scored in checks of 5 to 8 rows. The most likely next word differs in 1.4% of the positions on code and 5.4% on German. Texts, windows and limit were written down before the first run. **Thai leaves almost no room for another part that rounds on the M5.** The next one is measured on Thai first, together with all the others.
- **Qwen4's short prompts in one pass**, 31 December, in fast mode without a cache. The engine no longer stops four tokens before the end of a prompt, and the first word is sent before the draft reads the prompt. The first visible text with MTP on an M4 Max, new questions after a pause of 0.3 s, medians of 20, builds in turns:
  - About 47 tokens: 156 instead of 261 ms. About 65 tokens: 166 instead of 270 ms. About 190 tokens: 246 instead of 335 ms. Without the pause it takes 128, 140 and 218 ms.
  - <a id="new-texts"></a>**Texts that the engine has not read before take longer,** not only right after the start, as we first thought. Qwen4 has a lookup table of 11.5 GB that stays on the SSD, and a new text needs rows of it that are not in memory yet. Three rounds with DFlash2, 1 January 2027, the table removed from memory before each start, medians of the first reading against the same text again: at 50 tokens 166 and 163 ms on an M4 Max, 209 and 208 on an M5. At 190 tokens 264 and 241, 337 and 318 ms. At 3,900 tokens 3,908 and 2,915, 2,804 and 2,476 ms. It happens right after the start and also after at least 20 other questions, there somewhat less. Kept chats are not the cause. [All lengths, beside Splash](INFERENCE_COMPARISONS.md#qwen4-against-splash-193-on-an-m4-max-and-an-m5).
  - Answers can differ from the build before, because the rounding differs. Perplexity against stock llama.cpp, upper end with two standard errors, limit 1%: 96 prompts of 41 tokens +0.95%, of 190 tokens +0.28%. The 96 prompts of 65 tokens **missed** it with +0.65 ± 0.76%, upper end +1.42%. A second run with 288 new prompts of 65 tokens, with its rule written down before, passed with -0.41 ± 0.35%. Both runs weighted together give about -0.1% (calculated).
  - Exact mode still stops there and keeps the score bits.
- **These parts together**, fast mode as it is set by default on an M4 Max against exact mode, Qwen4, perplexity of 4,000 tokens each: documents -0.06 ± 0.40%, code -0.15 ± 0.28%, JSON 0.00 ± 0.11%, prose +0.18 ± 0.44%, Thai help pages -0.30 ± 0.44%. Only the Thai tokens were new. Help pages are easier text than our own Thai, of which no unused text was left.
- <a id="accuracy-in-chats"></a>**Answers in chats with several turns**, 1 January 2027, Qwen4 (IQ4_XS), fast mode as it is set by default on each Mac against stock llama.cpp b13044 on the same Mac. **On an M4 Max the loss is very small. On an M5 it is small but real, and only just within our limit. If you need the answers of the original, use exact mode.** 12 chats with code, documents, German and Thai, 30,769 tokens in the answers of turns 2 to 4. Change of perplexity and its upper end with two standard errors, limit 1% for the total:

  | | M4 Max | Upper end | M5 | Upper end |
  | --- | ---: | ---: | ---: | ---: |
  | **All, each prompt read in full** | **+0.09%** | **+0.21%** | **+0.75%** | **+0.97%** |
  | **All, with kept chats** | **+0.09%** | **+0.21%** | **+0.61%** | **+0.90%** |
  | Prompts above 2,048 tokens, in full | +0.10% | +0.32% | +0.66% | **+1.13%** |
  | Prompts above 2,048 tokens, kept chats | +0.10% | +0.32% | +0.68% | **+1.18%** |
  | Most likely next word differs | 2.0% | | 4.0 to 4.3% | |

  - **M5, prompts above 2,048 tokens:** a loss of more than 1% cannot be excluded there. These are 16 answers of 10 chats.
  - **M5, by kind of text**, read in full, three chats each: Thai +1.09% and German +0.92% lose most, documents +0.57%, code +0.42% least. All 12 chats came out worse, and the mean is 7 standard errors above zero. On plain texts we had seen no such loss.
  - **Not new on the M5:** the build before this release (`backend29`) gives the same score at every one of these tokens, in both ways of reading.
  - Kept chats are not the cause: with them the M5 comes out 0.15% ± 0.11 better than without. Most likely it is the M5's rounding when it reads many tokens at once, because its scores differ from the first token behind the prompt on. On plain texts we have measured [what each rounding costs and saves](#m5-rounding-price), inside chats we have not.
  - On the M4 Max reading the prompt did not round in our tests: in pieces of 41, 100, 190 and 2,048 tokens, all 2,047 scores of a document had the bits of stock. Smaller groups of tokens do round, as in the checks of drafted tokens, and so answers differ slightly.
  - **What was scored:** stock's own answers, always with its most likely next word, up to 1,024 tokens each. They were read in groups of 8 tokens, from the 129th on of 128, and not written. On such answers almost any change counts as a loss, so this is no proof of worse answers. Programs that send the reasoning of all earlier answers back are not covered.
  - **Right answers, M5:** on the same Mac and in the same mode, 1,080 questions on 60 English texts of about 4,000 tokens lost none that we can see. Fast mode answered 653 correctly and stock 643 (43 lost, 53 won): 0.93 points better ± 0.75, and with 95% confidence at most 0.34 points worse. The limit, set before, was 3 points. Every answer is a single word or number, so this says nothing about long chats, long answers, reasoning, German or Thai. Stock's answers are from the M4 Max.
  - Measured with a build that allows kept chats 1 GiB instead of 768 MiB and is otherwise the same.
- <a id="m5-rounding-price"></a>**What fast mode gives up on an M5 when it reads a prompt**, 1 January 2027, Qwen4 (IQ4_XS), M5 with 10 GPU cores. Four parts round there, and the M4 Max has none of them. **Without them, fast mode would be about as close to stock llama.cpp as stock's own ways of calculating are to each other, but reading would take 56% longer. So they stay on.** A trial build turned them off one by one:

  | Turned off | Distance from stock, mean KL | Most likely next word differs | Time for 2,048 tokens | Time for 4,096 tokens |
  | --- | ---: | ---: | ---: | ---: |
  | Nothing, as it is today | 0.0433 | 7.1% | | |
  | Window attention in 16 bits | 0.0449 | 6.7% | +11.5% | +16.3% |
  | Residual streams in 8 and 12 bits | 0.0433 | 6.8% | +15.7% | +12.0% |
  | Experts in 8 bits | 0.0413 | 6.6% | +10.7% | +10.1% |
  | Large projections in 8 bits | 0.0341 | 6.4% | +18.6% | +16.6% |
  | **All four** | **0.0177** | **4.2%** | **+56.6%** | **+56.3%** |
  | For comparison: stock without the matrix unit | 0.0183 | | | |

  - **No single part is worth turning off.** Each costs more than 10% of the time, which was our limit, and only the large projections help clearly. So there is no switch for them. Exact mode rounds nothing.
  - **Measured:** the distance over 6,141 places of three plain texts (documents, code, Thai), 2,048 tokens at once, one run. The time is the median of 6 readings from two engine starts, each against today's setting in the same run.
  - KL says how far all scores move, not whether answers get worse. Whether the loss inside chats would shrink in the same way was not measured.
- **[Qwen4 prompts on the Neural Engine](QWEN4_NEURAL_ENGINE.md)**, 31 December, M4 Max with macOS 26 only, in fast mode. It rounds and changes the most likely next word in 4.7% of the positions on documents and 1.5% on code. 1,080 questions showed no loss of right answers. Off by default until longer tests have passed. `MP_READ_NE=1` turns it on.

**On the M5** the same build works since 31 December: the GPU's matrix unit and the Neural Engine read long prompts, checks and the tree help with writing. The processor cores are left out, and Muse reads up to 2,048 tokens at once, because a Mac with 32 GB began to swap with 4,096. [Results for both chips](SPLASH_MUSE.md#where-we-are-faster-than-splash-and-where-not). Only the M5 with 10 GPU cores is tested.

On the M4 Max Muse reads up to 4,096 tokens at once. The engine takes about 20.7 GB after a long request, about 2 GB more than before these parts. `batch=2048` in `Engine` takes less memory and reads about 10% slower.

This test found a real fault. The [attention kernel for a few rows](../validation/gguf/build_t_attn_few.py) ordered its memory with `simdgroup_barrier`. That was right on the M4 Max, but on the M2 four of every eight rows were wrong. With `threadgroup_barrier` both are right, at the same speed. The M2's prompt kernel had the same barrier and always gave the right bits. It has the stronger one now, too. The faulty kernel was never published. Not checked: an M4 Max with an older macOS, and macOS 13 and 14 beyond compiling.

**M2 kernels added on 27 December.** Both modes have faster kernels for prompts and single tokens. They are on by themselves only on the M2, in exact mode only with macOS 15, where the score bits were compared. `MP_M2_UNIT=1` turns them on for a test on another chip, where their scores are not checked yet. Set it in front of `metalport gguf serve`, `run` or `beta_check`, and the start message names it. In the first 0.34.0b1 source `Engine` and the command line dropped this switch, `MP_M2_NO` and `MP_PAIR_WALK` without a word. The table below was measured before them.

**M4.** Tested on an M4 Max only, [with Muse and Qwen4](INFERENCE_COMPARISONS.md#muse-glimmer-15-30b). Before that, an M5 with its matrix unit turned off stood in for ordinary GPU cores: with `MP_M2_UNIT=1`, Qwen3.5 9B reached its first token 12% faster than stock after 1,927 prompt tokens, and whole requests took 7% less time. At 394 tokens and in generation the difference is within about 1%. All tokens were equal.

**Known limit on the M2.** With short prompts and a small model, some requests take about 1.6 times as long. macOS then runs the engine's CPU thread on efficiency cores and the GPU waits for it. A higher thread priority did not help. Qwen3.5 0.8B speeds measured on the M2 may contain such requests.

On the M2, exact mode reads prompts 1 to 9% faster than official llama.cpp on Qwen3.5. On Qwen2.5 and SmolLM2 the difference is below 1%. Generation differs by at most 2%. Tokens/s, median of three rounds, [raw data](../evidence/gguf/m2-modes):

| Model | Prompt tokens | Prompt, llama.cpp | Prompt, exact | Generation, llama.cpp | Generation, exact |
|---|---|---|---|---|---|
| Qwen3.5 9B Q4_K_M | 41 | 83.2 | 84.6 | 16.2 | 16.2 |
| Qwen3.5 9B Q4_K_M | 663 | 161.9 | 163.8 | 16.1 | 16.2 |
| Qwen3.5 9B Q4_K_M | 2,850 | 166.4 | 169.2 | 15.9 | 15.9 |
| Qwen3.5 0.8B Q4_K_M | 41 | 690.9 | 742.2 | 108.1 | 109.6 |
| Qwen3.5 0.8B Q4_K_M | 663 | 1,650.6 | 1,730.3 | 107.1 | 108.8 |
| Qwen3.5 0.8B Q4_K_M | 2,850 | 1,659.4 | 1,770.3 | 102.7 | 104.6 |
| Qwen3.5 0.8B, own conversion | 41 | 751.8 | 818.3 | 81.4 | 82.9 |
| Qwen3.5 0.8B, own conversion | 663 | 1,833.8 | 1,929.1 | 80.9 | 82.0 |
| Qwen3.5 0.8B, own conversion | 2,850 | 1,834.3 | 1,976.7 | 78.6 | 79.7 |
| Qwen2.5 | 41 | 473.8 | 474.0 | 56.3 | 56.0 |
| Qwen2.5 | 663 | 802.2 | 800.9 | 54.8 | 55.1 |
| Qwen2.5 | 2,850 | 758.0 | 757.8 | 52.0 | 52.3 |
| SmolLM2 | 41 | 1,891.8 | 1,888.0 | 145.2 | 147.5 |
| SmolLM2 | 663 | 3,409.7 | 3,405.9 | 139.0 | 141.1 |
| SmolLM2 | 2,850 | 2,716.0 | 2,715.5 | 122.7 | 124.0 |

Tokens are compared up to the first end token, at most 64. For SmolLM2 at 663 and 2,850 tokens that is only one token, so the equal score bits of all 64 rows are the stronger check there. Except for SmolLM2, the speeds come from a worker build that linked two library functions differently from the current source, with the same logic.

The worker reserves its rollback rows for recurrent models such as Qwen3.5 at the first speculative request, not at start. On the M2 this made direct generation 4 to 8% faster than the previous worker. It has not been run on an M5. Qwen4 keeps its rows from the start.

This holds for direct generation, the default. Lookup speculation on Qwen3.5 0.8B Q4_K_M gave the same tokens but other score bits, also with the Metal library of llama.cpp. Calibration does not accept such a route.

Check a Mac with [t_older_chips.mm](../validation/gguf/t_older_chips.mm) (compiler only) and [t_older_chips.py](../validation/gguf/t_older_chips.py) (tokens and speed against official llama.cpp). Set `GGML_METAL_TENSOR_DISABLE=1` to imitate an older GPU on an M5.

### Model-specific plugins

Plugins are compiled into the worker and explicitly selected for an engine instance. GGUF metadata can disqualify a plugin. It cannot supply executable code or activate a plugin on its own. The default is `none`. The first optional plugin, `qwen4-mtp`, requires the matching architecture and one next-token prediction layer. It replays target hidden states for its draft history. When replay is enabled, the experimental [retained first row](SHARED_PROJECTIONS.md) option (`--retain-first` or `retain_first=True`) lets the plugin reuse the first draft input of each matching commit. It is off by default. The target always retains all experts, tokens and vocabulary rows.

```sh
plugin_backend="$HOME/Library/Caches/MetalPort/engine-mtp-b13044"
python -m validation.gguf.build_engine --source "$src" --release "$release" \
    --out "$plugin_backend" --plugin qwen4-mtp
metalport gguf run --engine native --backend "$plugin_backend" --model "$model" \
    --plugin qwen4-mtp --predictor mtp --depth 3 --draft-rows 65536 --replay \
    --file prompt.txt --tokens 1024 --context 18432 --verify --stats
```

The shortlist affects only draft predictions. An incompatible model gets no active plugin. Check `engine.capabilities` and the reported fallback reason. `--gpu-select` requests backend greedy selection and remains experimental. The default host selector allows full-score audits.

For another model, implement `ProposalSource` in a separate header, register a metadata check and factory in [engine_plugins.h](../metalport/gguf/engine_plugins.h) and expose the name in the Python plugin choices. Keep model-specific state, prefill and replay in that plugin. Implement `checkpoint_size`, `save_checkpoint` and `load_checkpoint` to opt into reuse. A plugin without those hooks always starts fresh. Propose from committed history, rewind speculative state before returning and replay only the prefix passed to `commit`. Keep target acceptance and rollback in [engine.cpp](../metalport/gguf/engine.cpp). Add positive and incompatible-model tests.

## Reproduce the checks

```sh
metalport gguf benchmark-engine --backend "$backend" --model "$model" \
    --predictor lookup --file prompt.txt --tokens 64 --context 4096 --repeats 5 --output pair.json
python -m validation.gguf.engine_transfer --model "$model" --backend "$backend" --output transfer.json
python -m validation.gguf.engine_cache --model "$model" --backend "$backend" --output cache.json
python -m validation.gguf.engine_diverse --model "$model" --backend "$backend" --output diverse.json
python -m validation.gguf.engine_ceiling --source "$src" --model "$model" \
    --backend "$backend" --file prompt.txt --tokens 64 --output synthetic.json
```

The cache and diverse scripts intentionally request an incompatible plugin. Run them with one of the three smaller models below. The paired benchmark checks an official stock answer outside timing. It measures complete fresh token-ID requests inside one loaded worker, including IPC, prefill, drafting, verification and rollback. Loading, chat formatting, tokenization, calibration and score hashing are separate. A single qualifying prompt cannot enable a route. The transfer check trains no weights. It calibrates on two prompts, then checks another copy task and unrelated prose. The ceiling check compiles a separate temporary diagnostic binary, feeds known correct guesses, and forces one incorrect guess at each position. Production builds omit reference injection.

## M5 results

**Fresh requests.** For each model, two calibration prompts qualified suffix lookup for repetitive input. A third copying prompt used different content with the same instruction. The automatic policy selected lookup there and direct generation for the gardening question. Each pair below times lookup explicitly against direct generation in the same worker, with 64 output tokens, a 4,096-token context, host selection and no cache. The table gives the median time on each path and median of the five paired savings. All timed answers matched the stock IDs and text. The untimed score audits matched native direct generation.

| Model | Copy prompt tokens | Direct | Lookup | Paired time saved | Forced lookup on prose |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2 360M Instruct Q8_0 | 544 | 310 ms | 183 ms | 40.9% | 5.1% slower |
| Qwen2.5 1.5B Instruct Q5_K_M | 543 | 807 ms | 688 ms | 14.7% | 0.5% faster |
| Qwen3.5 0.8B Q8_0 | 523 | 594 ms | 495 ms | 16.9% | 24.8% faster |

SmolLM2 uses a Llama-style graph. Qwen2.5 is a dense transformer and Qwen3.5 is a hybrid. These tests cover three specific weights and a small set of inputs. Lookup has little to work with when no earlier suffix predicts the continuation. The untrained prose class illustrates both a regression avoided and a missed gain. The initial regular packed backend produced the same greedy tokens but changed scores on copying. The dedicated verification build uses direct-style short projections and passed the repeat checks. The measurements above use the latter build.

**Independent workloads.** All nine combinations of structured conversion, multilingual text and code refactoring across the three smaller models matched the stock answers and native direct score digests. Each exercised lookup and the fallback for a deliberately incompatible plugin. These are correctness checks. We did not time five pairs for these inputs.

The first multi-token build changed some code scores even when given perfect proposals. On the two dense graphs, matching the single-query Metal attention tuning during verification resolved the drift. Short verification blocks also stop at dense KV padding boundaries. The regular prompt graph retains its original tuning. A separate fix retains the terminal token ID in the result, so ended sequences match stock without printing a special token.

**Recovery.** A separate diagnostic on each model forced one rejection at every position from 1 to 7, then continued to 32 tokens. All 21 answers and FP32 score digests matched native direct generation. Fully accepted verification blocks at widths 4, 6 and 8 also matched. The diagnostic's synthetic rates exclude the cost of producing real guesses.

**Repeated requests.** The next table reports median worker time to first token over three fresh and three warm runs with a 256 MiB snapshot budget, an 8,192-token context and 32 requested output tokens. Input IDs were already tokenized. The repeated requests reused earlier model state. These timings do not measure fresh prompt processing speed.

| Model | Prompt tokens | Fresh | Repeated | Reused on a separate 4,608-token branch |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2 | 536 | 53.31 ms | 3.36 ms | 4,096 |
| Qwen2.5 | 534 | 169.23 ms | 2.09 ms | 4,096 |
| Qwen3.5 | 515 | 95.79 ms | 11.79 ms | 4,604 |

Repeated outputs, scores after eviction, and the changed long endings matched freshly evaluated inputs. The cache preserves batch boundaries to keep the same reduction order. The extra hybrid boundary near the end of Qwen3.5 allowed more reuse.

### Optional Qwen4 plugin

Single fresh requests on the same M5, using Qwen4-35B-A3B UD-IQ4_XS, depth 3, draft-only 65,536-row shortlist, output-free replay, 1,024 output tokens, 4,096-token batches and 2,048-token microbatches. The model was already loaded. Each run used a fresh context with 2,048 tokens of headroom.

| Prompt | Selection | Prompt tokens/s | Generated tokens/s | Worker time | Check against [direct](../evidence/qwen4/verification-logits.json) |
| --- | --- | ---: | ---: | ---: | --- |
| 16K orders | Host with score audit | 850.1 | 54.2 | 38.14 s | Text, every ID and FP32 score digest |
| 32K code | Host with score audit | 809.6 | 44.8 | 63.32 s | Text, every ID and FP32 score digest |
| 16K orders | GPU selection requested | 863.3 | 55.5 | 37.41 s | Text and every ID, scores unmeasured |

These are functional checks. The host measurements include hashing and cannot isolate the benefit of GPU selection. The 16K plugin accepted 717 out of 914 draft tokens and the 32K plugin accepted 650 out of 1,116.

**Why delay a new small predictor?** On 16K orders, a separate diagnostic supplied perfect guesses for free. Uninstrumented verification reached 76.4, 74.1 and 78.2 generated tokens/s at widths 4, 6 and 8. Separate instrumented runs matched the direct score digest. The fastest measured configuration still takes about 12.8 ms per emitted token. The 90 tokens/s goal allows 11.1 ms including drafting. Reduce target cost and repeat the bound before budgeting for training. A 105 tokens/s verification threshold would leave about 1.6 ms per token for a predictor. This bound applies to the tested path and widths only.

To reproduce the 16K check, use a new local fixture directory and the same weights as the saved reference. The [fixture instructions](../validation/gguf/README.md#target-only-verification-and-short-projections) also cover the 32K source input. Do not pass the recorded continuation into the runtime. The validation script uses it only after generation.

```sh
python -m validation.gguf.verification_fixture "$plugin_backend" "$model" orders-control --count 1024
python -m validation.gguf.engine_fixture --backend "$plugin_backend" --model "$model" \
    --folder orders-control --gold evidence/qwen4/verification-logits.json \
    --plugin qwen4-mtp --predictor mtp --depth 3 --draft-rows 65536 --replay --output replay.json
```

### Rules for GPU kernels

Measured on an M4 Max on 31 December 2026, with made-up weights. Breaking the first two rules can make a kernel several times slower, and nothing reports it: the pipeline still allows 1,024 threads for each group.

1. **Do not unroll the loop over the weights.** `FOR_UNROLL` is for the small loops over output and text rows. Unrolled, one kernel for a Q5_K matrix (2,048 x 12,288, 4 text rows, 4 weight rows) took 848 us. With a normal loop, and with 16-bit products, it took 67 us. The same change in 32 bits with 2 weight rows took 68 us. The likely reason is that the compiler moves all reads to the front, so that they are all alive at once.

   ```metal
   for (short i = 0; i < 8; ++i) {              // not FOR_UNROLL
       const half4 x0 = half4(text[i]), x1 = half4(text[pitch + i]);
       FOR_UNROLL (short r = 0; r < 2; ++r) {   // small: fine
           const half4 w = codes(r, i);
           sums[r] += float2(dot(w, x0), dot(w, x1));
       }
   }
   ```
2. **Keep few values alive.** A kernel that multiplied 36 experts of IQ4_XS, without reading any weights, took 1.8 ms with 2 text rows for each expert and 23.3 ms with 8, so 13 times as long for 4 times the work. Two text rows with 2 or 4 weight rows ran as fast as the weights could be read.
3. **Turn packed codes into 16-bit numbers in fast mode.** A byte to FP16 costs about half a multiply-add, a byte to FP32 about four. Scales and long sums stay in 32 bits. This rounds, so it is not for exact mode.
4. **Measure a new layout alone before building it,** at 2, 4 and 8 text rows, in turns with the kernel in use. The first kernel of a job can take twice as long as later.

### Engineering checklist

| Status | Work |
| --- | --- |
| Implemented | Persistent native worker, build manifest, CLI, Python API, streaming and local chat endpoint |
| Implemented | Full-vocabulary greedy selection, retained-score audits, per-stage timing, proposal counters and rollback |
| Implemented | Shared suffix lookup, opt-in adaptive depth, measured per-worker selection and direct fallback |
| Implemented | Bounded session reuse with direct generation, lookup or a checkpoint-capable plugin |
| Implemented | Explicit plugin registry, model capability checks and Qwen4 single-layer draft adapter |
| Implemented | Reproducible verification builds, paired benchmarks, synthetic verifier and forced rejection tests |
| Implemented | Exact and fast mode from one build, chosen when starting or with `set_mode` |
| Implemented | Server recovery after a stopped worker and a time limit for silent clients |
| Implemented | [One check of a finished build](../validation/gguf/README.md#check-a-finished-build) for each Mac, and CPU tests on GitHub |
| In progress | Runs of several hours, and fast mode with models other than Qwen4 |
| In progress | Broader 4K, 16K and 32K transfer grid, more model families, hardware beyond the M2 and M5 and repeat runs for defaults |
| In progress | Faster target projections, attention and recurrent verification, independent state inspection and memory profiling |
| In progress | Validating measured depth selection beyond coarse workload classes and testing new stateful plugins |
| Deferred | Independent trained predictor pending verifier throughput, training-data rights and separate evaluations |
| Outside current coverage | Stochastic sampling, concurrent batching and an independent model loader and graph backend |

[Machine-readable M5 results](../evidence/engine/m5.json) include per-pair timings, exactness hashes, diagnostic widths, model hashes and worker manifests. Raw prompts for the smaller-model tests are in the [transfer](../validation/gguf/engine_transfer.py), [cache](../validation/gguf/engine_cache.py) and [additional workload](../validation/gguf/engine_diverse.py) scripts.
