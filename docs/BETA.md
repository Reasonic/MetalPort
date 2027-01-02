# MetalPort Engine beta

Run a GGUF model on your own Mac, with faster reading of long prompts on an M5. Exact mode, the default, is made to give the same answers as llama.cpp b13044. Fast mode rounds, so its answers can differ. This is version 0.34.0b1, a beta for people who build from source.

## Is it for you?

| Mac | State |
|---|---|
| M5 (10-core, macOS 26.6) and M2 (16 GB, macOS 15.7) | Checked with real models before this release. [Results](../evidence/beta/README.md) |
| M5 Max | An earlier build ran there. This version did not |
| M4 Max | Tested after the beta with Qwen3.5 0.8B, Muse Glimmer and Qwen4. [Results](INFERENCE_COMPARISONS.md#muse-glimmer-15-30b) |
| M1, M3, other M4, M5 Pro | Should start. Never tested |

- **Use exact mode.** It is the default and gives the scores of llama.cpp. The check before this release used Qwen3.5 in Q4_K_M format. Test other models yourself with `--verify`, as shown below.
- **Fast mode is an experiment.** It rounds numbers and its answer quality was only tested with Qwen4. In chats it was measurably farther from llama.cpp on an M5 (perplexity +0.75%, upper end with two standard errors +0.97%) and hardly on an M4 Max (+0.09%, upper end +0.21%), so use exact mode if you need the original's answers. [The measurements](NATIVE_ENGINE.md#accuracy-in-chats)
- **One user, one Mac.** The server answers one request at a time (up to eight with [our own engine](NATIVE_ENGINE.md#metalports-own-engine), which fast mode takes for Muse Glimmer and Qwen4 on an M4 Max once you have [added it](#our-own-engine-muse-glimmer-and-qwen4-on-an-m4-max)), has no login and accepts connections from the same Mac only. Do not put it on a network.

## Install

You need Python 3.11 or newer, Git, CMake, Ninja and Apple's command line tools (`xcode-select --install`). Homebrew has the others: `brew install cmake ninja`. The build takes a minute or two. The model has to fit into memory together with your other programs. On a 16 GB Mac a 9B model in Q4_K_M format worked.

```sh
git clone https://github.com/Reasonic/MetalPort.git
cd MetalPort
python3 -m venv .venv && source .venv/bin/activate
python -m pip install . numpy
```

Get the two llama.cpp files that this version is made for, and check them:

```sh
mkdir -p ~/metalport-build && cd ~/metalport-build
curl -fLO https://github.com/ggml-org/llama.cpp/releases/download/b13044/llama-b13044-bin-macos-arm64.tar.gz
curl -fL -o source-b13044.tar.gz https://github.com/ggml-org/llama.cpp/archive/refs/tags/b13044.tar.gz
shasum -a 256 -c <<'SUMS'
ee75f05c618b39399ce0be6c9b91595f08c1f99b8cae276216997b22cd1c4c34  llama-b13044-bin-macos-arm64.tar.gz
ad7830a2dbae208cf8e94ac783dc6b15b62206913311e7d0c9bfbc9c5db01f0c  source-b13044.tar.gz
SUMS
tar -xzf llama-b13044-bin-macos-arm64.tar.gz && tar -xzf source-b13044.tar.gz
cd -
```

Build the engine from the MetalPort folder:

```sh
backend="$HOME/Library/Caches/MetalPort/engine-0.34.0b1"
python -m validation.gguf.build_modes --source ~/metalport-build/llama.cpp-b13044 \
    --release ~/metalport-build/llama-b13044 --out "$backend"
```

## Our own engine: Muse Glimmer and Qwen4 on an M4 Max

**Without the steps in this section llama.cpp's engine answers, also in fast mode.** The build above does not hold [our own engine](NATIVE_ENGINE.md#metalports-own-engine). It is chosen by itself only for Muse Glimmer Q4_K and Qwen4 35B-A3B IQ4_XS on an M4 Max with macOS 26 or newer. On other Macs and for other models you can skip this.

**State on 1 January 2027:** we followed all steps word for word from a fresh copy on an M4 Max with macOS 26.5.1 and 36 GB. Building took about two and a half minutes. Then our own engine answered a short and a long question with each of the two models. The program and its kernels were, byte for byte, those that we tested. Not covered: the downloads and `pip install`, because that Mac was offline and had copies of these packages, without PyTorch. This version is on the branch `metalport/beta-0.34`: use `git clone --branch metalport/beta-0.34` above. All commands belong into the MetalPort folder, with the same `.venv`.

1. **Write the Core ML models** that read long prompts on the Neural Engine. They hold no weights of Muse. Each one is tried on this Mac, so it uses the Neural Engine for a while:

   ```sh
   python - <<'PY'
   from validation.gguf import build_t_first, build_t_muse_halves
   build_t_muse_halves.models("build/share", "build/share-tool")
   build_t_first.both("build/share", "build/share-tool")
   PY
   ```

2. **Build both modes again, now with these models.** Only then does a long question use the Neural Engine. Without them answers work too, but long questions are read more slowly:

   ```sh
   both="$HOME/Library/Caches/MetalPort/engine-0.34.0b1-share"
   python -m validation.gguf.build_modes --source ~/metalport-build/llama.cpp-b13044 \
       --release ~/metalport-build/llama-b13044 --pieces build/share --out "$both"
   ```

3. **Build llama.cpp's libraries without Metal.** Our engine takes only the tokenizer and the chat templates from them. `GGML_NATIVE=OFF` lets the same files run on every Apple chip, not only on the one that builds them:

   ```sh
   cmake -S ~/metalport-build/llama.cpp-b13044 -B ~/metalport-build/words -G Ninja -DCMAKE_BUILD_TYPE=Release \
       -DCMAKE_OSX_DEPLOYMENT_TARGET=13.3 -DGGML_NATIVE=OFF -DGGML_METAL=OFF -DGGML_BLAS=OFF -DLLAMA_OPENSSL=OFF \
       -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF
   cmake --build ~/metalport-build/words --target llama-common
   ```

4. **Build our engine and put it beside the others:**

   ```sh
   zsh validation/gguf/build_own.sh build/own ~/metalport-build/llama.cpp-b13044 ~/metalport-build/words/bin
   zsh validation/gguf/build_qwen4_read_models.sh build/qwen4-read
   backend="$HOME/Library/Caches/MetalPort/engine-0.34.0b1-own"
   python -m validation.gguf.install_own "$both" build/own "$backend" build/qwen4-read
   ```

   The second line writes the seven Core ML models for long prompts of Qwen4 in a few seconds. They hold no weights, and no model file is read. For Muse Glimmer alone you can leave out this line and the last word of the last one.

5. **Get two model files**, a model and its draft.

   For Muse Glimmer: `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (15.7 GB) is in [Meta's GGUF release](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF). The draft model we tested is `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (1.9 GB). We have no record of its source and licence here, so check both before you use it.

   For Qwen4: `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` and its second part, 32 GB together ([checksums](QWEN4_BENCHMARK.md)), and a DFlash2 draft model that you [convert yourself](NATIVE_ENGINE.md#drafting-with-a-second-model). Our engine asks for about 23 GB of free memory and keeps 3 GB in reserve.

   MetalPort ships no model files.

6. **Start it with fast mode and the draft model.** The default is exact mode, which always uses llama.cpp:

   ```sh
   metalport gguf serve --backend "$backend" --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --mode fast \
       --plugin dflash2 --predictor draft --draft-model dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --port 8080
   curl http://127.0.0.1:8080/v1/engine
   ```

   For Qwen4 only the two file names change: `--model Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` and `--draft-model dflash2-Qwen4-35B-A3B-Q8_0.gguf`.

   `"engine": "metalport"` means that our own engine answers. With `"engine": "llama.cpp"` the field `reason` says why not.

## Use it

Ask one question. `--verify` also asks llama.cpp and shows the answer only if both agree:

```sh
model=/path/to/model.gguf
metalport gguf run --engine native --backend "$backend" --model "$model" \
    --prompt "Name three uses of fresh basil." --tokens 100 --verify
```

Start a local server with an OpenAI-style chat address:

```sh
metalport gguf serve --backend "$backend" --model "$model" --context 4096 --port 8080
```

Clients must send `temperature` 0 or leave it out, and the model name `metalport` or none. Tools, images and fields such as `top_p` are refused. [All options](NATIVE_ENGINE.md)

## Check your own Mac

This uses the GPU for one to three minutes and compares scores, tokens and text with llama.cpp. It also stops the engine on purpose to see whether the server recovers:

```sh
python -m validation.gguf.beta_check --backend "$backend" --model "$model" --out check.json --use-gpu
```

## Known limits

- **Not proven for long use.** The longest check so far lasted a few minutes. Add `--soak 30` to the check to test half an hour.
- **Memory.** If memory runs out, the running request fails and the next one loads the model again. Use a smaller `--context` or a smaller model.
- **Speed differs by Mac.** On the M2, exact mode is about as fast as llama.cpp. Short prompts with small models sometimes take about 1.6 times as long there.
- **Drafting** turns itself off in exact mode where equal scores are not proven.
- **Qwen4's fast mode on an M5** loses a little accuracy inside chats, 0.75% in perplexity. With prompts above 2,048 tokens more than 1% cannot be excluded. [Measured values](NATIVE_ENGINE.md#accuracy-in-chats)
- **Programs that send all earlier reasoning back** are covered by no accuracy check yet.
- **Chats are kept in memory** by default in fast mode for Qwen4, and for Muse Glimmer on an M4 Max. On other chips that stays off for Muse Glimmer until its checks are complete there.
- **Texts that the engine has not read before** take longer to the first word with Qwen4, because parts of its lookup table come from the SSD first: about 0.02 s at 190 tokens, 0.3 s (M5) to 1 s (M4 Max) at 3,900. [Details](NATIVE_ENGINE.md#new-texts)

## Go back or remove it

The engine lives in its own folder and changes no other program. Stop the server, then delete the `engine-0.34.0b1` folder in `~/Library/Caches/MetalPort` and the `metalport-build` folder.

## Report a problem

[Open an issue](https://github.com/Reasonic/MetalPort/issues) with your chip, macOS version, model file name and `check.json`. The file holds no prompts or paths. The terminal output of the server can hold local paths, so read it before you post it.
