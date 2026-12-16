# MetalPort performance on Apple M5

[Automatic runner](#automatic-runner) · [Compare alternatives](#comparison-with-other-projects) · [Language, vision and speech](#language-vision-and-speech) · [Mamba](#mamba) · [FastWan](#fastwan) · [Upscaling and 3D](#upscaling-and-3d) · [Reproduction](#reproduction)

These measurements come from a MacBook Pro with an Apple M5, a 10-core GPU and 32 GB of unified memory. The PyTorch tests used 2.9.1. FastWan used MLX 0.32.5. The report separates two questions.

- **How much does CUDA compatibility cost?** The v0.13 CPU benchmark compares the same pretrained model with and without MetalPort. Source placement brought the one-token median overhead down to 0.2%. Its effect was small on longer inputs.
- **How fast can a tuned Mac implementation run?** Earlier GPU experiments used [specialized runners](RUNNERS.md). They change kernels, precision, layout or the amount of work. Their gains apply to those implementations and inputs.

On MPS, both placement modes passed the original six unchanged demos. The v0.15 suite covers 21 entry points. The earlier tables retain their original runtime versions and timings. HED ran within 0.2% of native PyTorch across the five median timings. The specialized FastWan runner took 26.5% less time than FastMetal-QAD on the tested prompt, with visibly different output. The measurements below cannot separate the cost of CUDA from differences in GPU hardware or establish a ranking against NVIDIA GPUs.

## Custom CUDA and Triton kernels

MetalPort v0.15 ran the original [BigVGAN mel-to-waveform demo](https://github.com/NVIDIA/BigVGAN/blob/7d2b454564a6c7d014227f635b7423881f14bdac/inference_e2e.py) with `--use_cuda_kernel` and the original [Mamba generation benchmark](https://github.com/state-spaces/mamba/blob/34076d664838588a3c97727b263478ab9f621a07/benchmarks/benchmark_generation_mamba_simple.py) with two pretrained checkpoints. The upstream files and weights stayed unchanged. The local runner intercepted reviewed imports and a graph dispatcher in memory. All strict trials disabled implicit MPS fallback, forced weights-only loading and checked layer placement. We did not measure NVIDIA hardware.

### Unchanged script results

| Script | Before kernel adapters | MetalPort v0.15 | mpsify | TorchDevice |
| --- | --- | --- | --- | --- |
| BigVGAN base 22.05 kHz, 80 mel bands | Missing CUDA toolkit | Passed | Missing CUDA toolkit | Missing CUDA toolkit |
| Mamba, 130M and 370M | Missing `selective_scan_cuda` | Both passed | Missing extension | Missing extension |

Both MetalPort placement modes passed. We retested [mpsify](https://github.com/rgabhi2526/mpsify/tree/3514a37cbecaf533e663fd4926306c1afc80ebc5) and [TorchDevice](https://github.com/unixwzrd/TorchDevice/tree/8314b79d78822817e3db2931bdd035d1526296cc) with the shim imported first and the fallback variable unset. The failures persisted. The results reflect missing CUDA dependencies in these environments. Mamba failed on the scan import before the competitors could reach its Triton calls.

The suite now covers 21 distinct scripts, counting both Mamba checkpoints as one script. The [38 regression checks](evidence/round18/regression.json) reproduced every saved artifact hash from the 19 earlier scripts in both placement modes. MetalPort v0.15 passed **21/21** with the SAM precision opt-in and **20/21** without it. The pinned competitors passed **4/21** and **0/21** respectively, including four earlier missing CuPy imports per competitor. These are results for the chosen versions, argument sets and fixtures.

### Output agreement

- BigVGAN ran the new Metal activation 146 times across two LibriSpeech clips. Each output contained 44,288 samples. Both placement modes produced byte-identical WAVs. The largest difference from the upstream unfused PyTorch CPU run was one 16-bit PCM count. Signal-to-noise ratios were 87.37 and 90.84 dB. No subjective audio test was conducted.
- The official Mamba script requested CUDA graphs. A fingerprinted adapter selected its built-in eager branch. The trace recorded 96 Metal prefill scans, 672 Metal state updates and 800 PyTorch RMS normalizations for the 130M benchmark, including its initial call and three repeats. The 370M counts were 192, 1,344 and 1,568. Timing uses synchronization outside the forward. CUDA graph replay and CUDA event timing remain unsupported.
- Mamba generated eight greedy tokens from a five-token prompt. The two MetalPort modes produced identical logits for each model. Relative L2 errors against independent Transformers FP32 CPU logits were 0.162% for 130M and 0.342% for 370M. All 48 greedy token IDs agreed across the original prompt and two held-out prompts for both models combined. This is a small consistency check. It does not establish exact logit equality or long-context quality.

[Script traces, initial failures and quality](evidence/round18/cli.json) · [Held-out prompts and token IDs](evidence/round18/heldout.json) · [Reproduction, commits and checksums](experiments/next/round18/README.md)

### v0.15 release checks

The installed 0.15.0 wheel passed 140 tests on the M5. Its 54 runtime files matched the staged source. We reran BigVGAN, Mamba-130M and Mamba-370M in fresh processes with both placement modes and implicit MPS fallback disabled. All six [GPU checks](evidence/round18/wheel-mps.json) reproduced the recorded layer placements, operator counts and SHA-256 hashes of the WAV files or logits. This compares the wheel with the tested MetalPort code. CPU agreement is measured separately above. The [offline package check](evidence/metalport-0.15.0-wheel.json) also exercised the installed CLI and a subset of 69 tests.

### Resident speed with the kernel adapters

Median synchronized milliseconds per call, lower is better. A call synthesizes one two-second clip or processes the prompt and generates eight tokens with a fresh recurrent cache. Each row uses the original upstream network. File loading, tokenizer setup and export are outside the timed region.

| Network | MetalPort source | MetalPort dynamic | Source setup | Peak process RSS, source |
| --- | ---: | ---: | ---: | ---: |
| BigVGAN, 173 mel frames | 83.39 | 83.47 | 1.38 s | 561 MiB |
| Mamba-130M | 60.46 | 79.50 | 2.76 s | 1,274 MiB |
| Mamba-370M | 120.32 | 156.60 | 3.61 s | 2,650 MiB |

The source path synthesized 44,288 samples at 22.05 kHz in 83.39 ms, about 24× real time. BigVGAN's fused FP32 Metal activation reduced resident latency by **68.7%** compared with the same generator using its unfused operations on native MPS. The resulting **3.19×** speedup excludes startup. It applies to this model, input and device.

### Portable speed controls

To measure successful execution under every runtime, we separately loaded BigVGAN with its standard PyTorch activation and used Transformers 4.57.3 for Mamba. All five configurations used the same portable implementation within each row. All produced identical output hashes within each row. A portable result does not count as passing the original CUDA script.

| Portable network, ms | Native MPS | MetalPort source | MetalPort dynamic | mpsify | TorchDevice |
| --- | ---: | ---: | ---: | ---: | ---: |
| BigVGAN, unfused FP32 | 266.36 | 266.78 | 266.31 | 266.94 | 266.58 |
| Transformers Mamba-130M | 83.20 | 79.96 | 91.50 | 84.60 | 132.33 |
| Transformers Mamba-370M | 163.59 | 159.00 | 180.42 | 166.82 | 259.20 |

The two language implementations used identical checkpoint files, tokenizer, input IDs and greedy decoding. The state-spaces implementation preserves FP32 dynamics and skip parameters with FP16 projections. The Transformers control loads all weights in FP16 on MPS. The model code, precision details and cache operations differ. The timing difference between the tables cannot be attributed solely to the Metal kernels.

The [63 process records](evidence/round18/resident.json) contain all sample timings, setup, RSS, precision, route counts and numerical comparisons. We rotated order across three rounds. Each fresh process checked placement, warmed once and measured three synchronized calls. We report the median of the three process medians. Setup runs from the torch import to synchronized placement. Peak process RSS includes host allocations. The portable results and the kernel results use separate output references. The adapter benchmarks also verified that their Mamba logits matched the original script trace exactly.

## UniMatch and Swin2SR

The local build ran three more original entry points from two repositories, with implicit fallback disabled in both placement modes. Each script can also run on CPU. The GPU tests verified actual MPS input tensors, weights, intermediate layers and final outputs. No new model-specific runtime rules were needed. UniMatch imports an older Matplotlib function, so we isolated Matplotlib 3.10.1 for all runtimes.

| Original inference script | Inputs and settings | Difference from native CPU output |
| --- | --- | --- |
| [UniMatch GMFlow](https://github.com/autonomousvision/unimatch/blob/943a99006950ab6c84ea72a72beb147fdd03c19a/main_flow.py) | Two consecutive DAVIS pairs, 320×576, two scales and six refinements | Mean endpoint differences of 0.0000434 and 0.0000406 px in exported FLO files. Maximum 0.0222 px |
| [UniMatch GMStereo](https://github.com/autonomousvision/unimatch/blob/943a99006950ab6c84ea72a72beb147fdd03c19a/main_stereo.py) | One Middlebury pair, 320×480, two scales and three refinements | Mean absolute disparity difference of 0.0000756 px in the exported PFM. Maximum 0.0122 px |
| [Swin2SR classical ×2](https://github.com/mv-lab/swin2sr/blob/6f25d7689813f7dd12c5a212b638066fa71bc9e6/main_test_swin2sr.py) | All five Set5 images, full-frame inference | 69 of 1,702,368 channel values changed by one. Mean RGB PSNR against the high-resolution originals was 36.2253 dB on both devices |

These are small numerical comparisons. UniMatch predictions were resized back to the original image grids by the scripts. The stereo input is smaller than the upstream high-resolution demo. The reported differences measure agreement with the same models on CPU, without ground-truth evaluation of flow or disparity.

Both MetalPort modes passed 3/3. [mpsify](https://github.com/rgabhi2526/mpsify/tree/3514a37cbecaf533e663fd4926306c1afc80ebc5) passed both UniMatch scripts and reproduced the MetalPort FLO and PFM hashes. [TorchDevice](https://github.com/unixwzrd/TorchDevice/tree/8314b79d78822817e3db2931bdd035d1526296cc) rejected the MPS device during CUDA checkpoint restoration. Both shims failed TorchScript compilation while importing timm for Swin2SR. Retesting with each shim imported first and the fallback variable unset gave the same completion counts. We forced weights-only loading throughout.

Together with the [previous sixteen](#script-compatibility-across-sixteen-projects), the strict suite completed **19/19** locally with the SAM precision opt-in, **18/19** without it, **4/19** with mpsify and **0/19** with TorchDevice. Four cases per competitor failed on a missing CuPy import. The sample contains related projects and multiple scripts from the same repository. These counts do not predict success on an arbitrary CUDA program.

### Matched FP32 inference

Median synchronized latency in milliseconds on the M5. For this diagnostic we built networks and loaded the same CPU fixtures before enabling the runtime. The measurements cover a complete network forward and exclude CLI setup, file handling and final resizing. Each cell is the median of three fresh processes in rotated order. Each process checked placement, warmed up twice and timed five calls. All 54 trials matched their native MPS input and output hashes.

| Work per forward | Native MPS | MetalPort source | MetalPort dynamic | mpsify | TorchDevice | Source with MPS factories |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GMFlow, first DAVIS pair | 392.646 | 392.741 | 393.937 | 392.936 | 389.364 | 389.249 |
| GMStereo, Middlebury | 224.798 | 225.157 | 225.803 | 225.134 | 221.802 | 222.305 |
| Swin2SR, padded 136×136 butterfly | 537.136 | 535.170 | 537.697 | 535.478 | 530.816 | 530.431 |

Setup from PyTorch import through synchronized placement took 0.43–1.35 seconds across the medians. Median peak process RSS ranged from 370 to 527 MiB. Process memory includes host allocations. The final column forces MPS as the default for temporary tensors inside each forward only. Relative to source placement this saved 0.89% for GMFlow, 1.27% for GMStereo and 0.89% for Swin2SR. These gains are small and overlap some trial ranges.

[Script outputs and errors](evidence/round17/cli.json) · [All trials and setup measurements](evidence/round17/resident.json) · [Reproduction and asset pins](experiments/next/round17/README.md)

### When to create temporary tensors on MPS

The [opt-in Python helper](SPEED.md#local-experiment-with-temporary-tensors) compares normal placement with a scoped MPS device context. It tests for identical output bytes, a minimum 1.03× speedup and a majority of paired wins on every calibration example. The following timings come from a separate alternating run in inference mode. Each choice used six samples per path. Calibration time includes validation and those repeated forwards.

| Network | Normal median | Scoped median | Calibration | Selected |
| --- | ---: | ---: | ---: | --- |
| SwinIR-S | 145.34 ms | 137.35 ms | 2.27 s | Scoped MPS |
| GMFlow | 393.07 ms | 389.37 ms | 6.29 s | Normal |
| GMStereo | 225.01 ms | 222.44 ms | 3.59 s | Normal |
| Swin2SR | 537.72 ms | 531.37 ms | 8.57 s | Normal |

All four scoped forwards matched their reference bytes on a vertically flipped input held out of calibration. For SwinIR-S, the selected callable reduced the held-out median from 145.38 to 137.52 ms over six alternating pairs, a 5.4% reduction. At that rate it takes roughly 290 similar calls to recover the calibration cost. Use this for repeated inference. A single image is unlikely to benefit. The broader device context can affect unrelated allocations, so the CLI retains its existing defaults. See [calibration samples and held-out checks](evidence/round17/calibration.json).

## Three more vision projects

The v0.15 development build ran three more original entry points with both placement modes. SwinIR ran on the first attempt. YOLOX needed a shared fix for legacy tensor type names. Segment Anything (SAM) needed an opt-in for inferred float64 NumPy inputs. We reran the previous 13 projects in both modes and reproduced [all 26 sets of artifact hashes](evidence/round16/regression.json).

| Entry point | Tested work | MPS agreement with the upstream CPU run |
| --- | --- | --- |
| [YOLOX-S](https://github.com/Megvii-BaseDetection/YOLOX/blob/6ddff4824372906469a7fae2dc3206c7aa4bbaee/tools/demo.py) | One lossless video frame of the supplied dog photo, 640×640 detector input | Same four detections and classes. Maximum coordinate difference 0.000184 px or less. Identical decoded annotated frame |
| [SAM ViT-B](https://github.com/facebookresearch/segment-anything/blob/dca509fe793f601edb92606367a655c15ac00fdf/scripts/amg.py) | Same photo, 1024×1024 padded encoder input, 4×4 point grid in four batches | All three masks identical. Maximum change in predicted IoU or stability score below 0.000009 |
| [SwinIR-S ×2](https://github.com/JingyunLiang/SwinIR/blob/6545850fbf8df298df73d81f3e8cba638787c8bd/main_test_swinir.py) | Five Set5 images at twice their input resolution | 43 of 1,702,368 output channel values differed by one. Mean RGB PSNR against the high-resolution originals was 35.95 dB |

YOLOX profiles a separate CPU model before loading weights. All 83 convolutions on the real frame ran on MPS. Box comparisons apply the same CPU postprocessing to each set of raw predictions. The video demo also ran its own suppression and export. The original image demo waits for a keypress, so we verified the video input decoded to the same pixels. These are numerical checks on a small sample. They cannot establish detection or segmentation accuracy on a validation dataset.

PyTorch returned `torch.mps.FloatTensor` from a tensor type query and rejected that string when YOLOX used it to convert a grid. MetalPort maps supported names to device and dtype. SAM passed NumPy doubles to an MPS tensor constructor. Native MPS and both competitors rejected them. The local [input option](COMPATIBILITY.md#new-in-v015) checked all four batches for exact FP32 representability. Arbitrary float64 inputs remain unsupported. Downstream arithmetic uses FP32.

### Script compatibility across sixteen projects

The local build completed 15/16 without the precision opt-in and **16/16** with the option for SAM. The [previous four](#competitors-on-the-four-new-projects) and [first nine](#local-nine-project-comparison) contribute the earlier results. The pinned mpsify and TorchDevice versions completed 2/16 and 0/16 respectively in the strict suite. Each encountered four missing CuPy dependencies. SwinIR can run on CPU when CUDA is unavailable. The suite checks whether the requested network actually ran on MPS.

On the three new projects, each competitor failed both with implicit fallback disabled and when imported first with its default fallback settings. mpsify hit the same type string failure in YOLOX. TorchDevice placed a profiler's float64 counter on MPS. Both rejected SAM's float64 coordinates and failed TorchScript compilation while importing timm for SwinIR. All trials used weights-only loading. These results apply to the pinned package and dependency versions.

### Matched network timings

Median synchronized FP32 latency in milliseconds, lower is better. Each network and its input were prepared on CPU before enabling the runtime. This bypasses startup failures and measures only the work listed. Each successful run matched the native input and output hashes. We used three rotated rounds, fresh processes, a placement check, two warmups and five synchronized calls. Each cell is the median of three process medians.

| Work per call | Native MPS | MetalPort source | MetalPort dynamic | mpsify | TorchDevice |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOX-S before grid decode and NMS | 12.056 | 11.791 | 11.838 | 11.816 | 12.021 |
| SAM ViT-B image encoder only | 821.992 | 822.955 | 824.044 | 822.220 | 814.184 |
| SwinIR-S ×2, padded 136×136 butterfly | 150.858 | 149.560 | 152.825 | 151.452 | 138.313 |

Setup through synchronized placement took 1.00–1.22 seconds across the process medians. Median peak process RSS for the SAM encoder ranged from 1,067 to 1,078 MiB. The [individual trials](evidence/round16/resident.json) separate preparation and process memory from forward latency.

TorchDevice had the lowest SwinIR median. Its shifted-window mask was created on MPS, while the other tested source path built the mask on CPU and moved it. In a [separate paired experiment](evidence/round16/factories.json), we scoped `torch.device("mps")` to the loaded MetalPort source forward. Four alternating pairs reduced the median from 151.10 to 138.13 ms (8.6%) with identical output. This setting affects other factories too. Its effect across models is unverified, so it remains experimental.

[CLI checks, failures and output hashes](evidence/round16/validation.json) · [Reproduction and pins](experiments/next/round16/README.md)

## Four additional projects on the M5

The [published v0.14 wheel](https://github.com/Reasonic/MetalPort/tree/v0.14) ran three of four new projects unchanged in both placement modes. With the local single-device changes, all four ran on the M5. The [previous nine projects](#local-nine-project-comparison) also reproduced their earlier artifact hashes in both modes. This brings the local sample to **13 of 13**. The result applies to these pinned inputs and entry points. Two of the four new models also have native CPU paths.

| Original entry point | v0.14 GPU | Local GPU | Agreement with CPU |
| --- | --- | --- | --- |
| [MelGAN](https://github.com/seungwonpark/melgan/blob/aca59909f6dd028ec808f987b154535a7ca3400c/inference.py) speech vocoder | Passed | Passed | Two 22.05 kHz outputs, 44,288 samples each. Maximum difference one PCM count. SNR 87.23 and 89.46 dB |
| [Zero-DCE](https://github.com/Li-Chongyi/Zero-DCE/blob/e0f4adc54d0f23348c4a9b84acc08fe8778d5bfd/Zero-DCE_code/lowlight_test.py) low-light enhancement | Passed | Passed | Six images. Three decoded JPEGs matched exactly. Across three BMPs, 32 channel values differed by one |
| [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting/blob/53d74c6826735f01f4406b5ca9075eee27bec094/inference.py) | Passed | Passed | Four three-frame chunks with recurrent state. Seven alpha and 169 RGB channel values differed by one across 12 frames |
| [RetinaFace](https://github.com/biubug6/Pytorch_Retinaface/blob/b984b4b775b2c4dced95c1eadd195a5c7d32a60b/detect.py) MobileNet 0.25 | CUDA device query failed | Passed | 26 detections on the supplied image. Matched boxes and landmarks differed by at most 0.000062 px. One displayed score differed at four decimals, so the annotated JPEG differs |

The first two CLIs hardcode CUDA and used MetalPort CPU controls. The other two used the upstream CPU options as controls. For RetinaFace, each run repeats one image 100 times. We scored the first forward with identical CPU decoding and NMS, using the demo's 0.6 display threshold. The [checkpoint mirror](https://huggingface.co/nutPace/openface_weights/tree/3844412b54706ed0a930b99589508ed3c101f39e) supplied the detector and backbone. These comparisons measure numerical agreement, without ground-truth accuracy or subjective audio quality scores.

The shared fix gives transformed code a single logical device ordinal on hosts without CUDA. A checkpoint callback that calls `storage.cuda(0)` uses the target's storage copy and keeps shared storage intact. The loader still executes the original callback. Changing device indices, a live CUDA runtime and multi-GPU replication remain outside this path. CUDA availability checks are untouched. The GPU runs disabled implicit fallback and verified layer tensors or TorchScript graph placement. The upstream detector still explicitly uses CPU postprocessing.

### Synchronized resident inference

On the 32 GB M5, we placed the original FP32 networks and inputs once, warmed each three times, then alternated the order of 12 paired samples. CPU used four PyTorch threads. The medians below exclude loading, device transfers for the initial inputs, file I/O and export. MelGAN includes waveform postprocessing, RVM resets recurrence for each 12-frame clip and RetinaFace ends at the raw predictions. The timings measure the CPU and MPS backends after placement. They do not isolate the overhead of the compatibility layer.

| Work per sample | CPU | MPS | CPU time / MPS time |
| --- | ---: | ---: | ---: |
| MelGAN, 173 mel frames | 56.18 ms | 18.73 ms | 3.00× |
| Zero-DCE, 480×640 | 269.20 ms | 21.28 ms | 12.65× |
| Robust Video Matting, 12 frames at 320×180 | 820.30 ms | 44.25 ms | 18.54× |
| RetinaFace, 1024×624 | 25.88 ms | 8.43 ms | 3.07× |

[Raw timings](evidence/round15/resident.json) · [CLI results and placement](evidence/round15/validation.json) · [Regression hashes](evidence/round15/regression.json) · [Fixtures and reproduction](experiments/next/round15/README.md)

### Competitors on the four new projects

The local MetalPort build completed **4/4** unchanged CUDA entry points with validated outputs in each placement mode. The v0.14 wheel completed **3/4**. [mpsify](https://github.com/rgabhi2526/mpsify/tree/3514a37cbecaf533e663fd4926306c1afc80ebc5) and [TorchDevice](https://github.com/unixwzrd/TorchDevice/tree/8314b79d78822817e3db2931bdd035d1526296cc) each completed **0/4**. We ran the competitors first with implicit MPS fallback disabled and again with each shim imported before PyTorch and the fallback variable unset. The same errors occurred both times. We forced weights-only loading in every run. RVM also accepts an explicit native MPS argument. All 24 native alpha and foreground PNGs matched the local MetalPort files byte for byte.

| Unchanged script | mpsify failure | TorchDevice failure |
| --- | --- | --- |
| MelGAN and Zero-DCE | Loading hit an invalid `isinstance` check on the patched CUDA device type | CUDA restore rejected `mps:0` |
| Robust Video Matting (RVM) | TorchScript rejected a wrapped function with variable arguments | Checkpoint loading rejected `mps` as a CUDA device |
| RetinaFace | Checkpoint storage attempted a CUDA allocation | Storage transfer requested the missing `torch.mps.device` |

Across these four and the [earlier nine](#local-nine-project-comparison), the strict runs completed 13/13 locally, 2/13 with mpsify and 0/13 with TorchDevice. The earlier comparison includes four missing CuPy imports for each competitor. These counts describe the selected entry points, dependencies and versions on this Mac.

#### Resident latency in milliseconds

To isolate network speed, a separate harness requested CPU checkpoint mapping, moved the FP32 inputs and networks to the GPU and kept each runtime active. We verified weights, layer tensors or frozen graph placement, and outputs on MPS with implicit fallback disabled. All successful runs matched the corresponding native input and output hashes. The eager and frozen matting outputs had different hashes, so each has its own native reference.

| Work per call | Native MPS | MetalPort source | MetalPort dynamic | mpsify | TorchDevice |
| --- | ---: | ---: | ---: | ---: | ---: |
| MelGAN, 173 mel frames | 18.341 | 18.375 | 18.326 | 18.364 | 18.253 |
| Zero-DCE, one image | 20.845 | 20.873 | 20.894 | 20.849 | 20.847 |
| RVM, 12 frames, frozen TorchScript | 37.049 | 37.091 | 37.058 | Compile error | Compile error |
| RVM, 12 frames, eager | 44.880 | 44.851 | 45.964 | 45.158 | 45.106 |
| RetinaFace, before NMS | 4.994 | 4.971 | 5.156 | 5.291 | 5.048 |

Source placement stayed within 0.5% of native median latency across all five cases. The clearest advantage here is script compatibility. Small differences often overlap the observed trial ranges. For example, RetinaFace source medians ranged from 4.888 to 5.123 ms across processes, and native medians ranged from 4.917 to 5.272 ms. Dynamic placement was 3.24% above native on RetinaFace and 2.41% above native on eager RVM.

Each cell summarizes five fresh processes with rotated order. Each process ran one placement check, three warmups and 12 individually synchronized calls. We took the median of the five process medians. The preparation interval starts before importing PyTorch and ends when the model and inputs are synchronized, before the first forward. Frozen RVM took 2.55 s to prepare natively and 2.59 s with source placement. Eager preparation ranged from 0.88 to 1.15 s across runtimes. Median peak process RSS for eager RVM ranged from 463 to 564 MiB. RSS includes host memory and cannot isolate GPU allocations.

For RetinaFace, the first harness created a mean tensor on the default device. TorchDevice placed it on MPS while the image was on CPU. We repeated all five configurations with a NumPy-backed CPU mean. The native input and prediction hashes stayed identical. The table uses only this second series. Both series remain in the evidence. For RVM, both competitors also failed scripting after isolated checkpoint loading, so we ran all five in eager mode as a separate diagnostic. These network timings exclude CLI startup, image decoding and file export.

[Trials, setup, memory, output hashes and failures](evidence/round15/competitors.json) · [Replay instructions](experiments/next/round15/README.md#compare-runtimes)

## Local nine-project comparison

These follow-up tests are outside the [published v0.13 commit](https://github.com/Reasonic/MetalPort/commit/eb245a18ccdba9375857f544cdea832c5de01d94). We used the same M5, PyTorch 2.9.1, pinned scripts and weights, original CLI defaults for CUDA and explicit `PYTORCH_ENABLE_MPS_FALLBACK=0`. We checked outputs and actual MPS layer execution. A failed full script can still have a functional network. Five projects share a maintainer. Coverage is specific to this sample.

| Unchanged entry point | v0.13 | Local | mpsify | TorchDevice |
| --- | --- | --- | --- | --- |
| PWC-Net, LiteFlowNet, UnFlow, SepConv (4) | 4 passed | 4 passed | Missing CuPy | Missing CuPy |
| HED | Passed | Passed | Passed | Export rejected `numpy(force=True)` |
| nanoGPT | Passed | Passed | Passed, FP32 | Checkpoint device error |
| [RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo/tree/6e93ed2169bd858dbb43033988563f3b0bb49506) | Passed | Passed | Checkpoint device error | Checkpoint device error |
| [Restormer](https://github.com/swz30/Restormer/tree/68dc6ac472db26f16361150cb7a96a1bc87da93f) | IPC cleanup error | Passed | IPC cleanup error | DataParallel device mismatch |
| [CRAFT](https://github.com/clovaai/CRAFT-pytorch/tree/e332dd8b718e291f51b66ff8f9ef2c98ee4474c8) | Passed | Passed | Checkpoint device error | Checkpoint device error |
| Completed with validated output | 8/9 | 9/9 | 2/9 | 0/9 |

[Script evidence](evidence/next/support.json) covers dynamic and source placement for both MetalPort versions. All four missing CuPy imports per competitor are dependency failures. The two shims provide no tested substitute here. TorchDevice reached HED export but failed before writing the PNG. mpsify produced the expected PNG. Its nanoGPT run produced 100 characters and the same first top token with FP32 linear layers, while MetalPort used FP16 linear layers. No performance claim compares those precisions. This is a strict MPS comparison. Neither competitor was tested exhaustively under all fallback or AMP settings.

The local build uses the native single-module DataParallel wrapper on CPU/MPS, checks requested indices, preserves `.module` and `module.` keys and rejects multi-device requests. `ipc_collect` counts as redundant housekeeping only without an available or initialized CUDA runtime. CUDA IPC, distributed computation and multi-GPU replication are unsupported. The [test and dependency notes](experiments/next/bench/README.md) explain the isolated VGG import. No upstream files or trained parameters changed.

- RAFT-Stereo used 32 updates, regular PyTorch correlation and the Middlebury model on [Cones](https://vision.middlebury.edu/stereo/data/scenes2003/). Saved disparity differences from CPU averaged 0.00186 px, with p99 0.0296 px and maximum 1.307 px. On known ground truth pixels the MPS mean error was 0.55362 px vs 0.55383 on CPU. One scene cannot establish dataset accuracy.
- Restormer's motion model used the project's own degraded portrait, a defocus example. Two of 547,200 RGB values changed by one level against CPU (102.50 dB). This measures agreement only. The image has no paired sharp target in this test.
- CRAFT used the original `--cuda false` control and the default CUDA path with identical input. All 56 ordered eight-coordinate boxes matched exactly. No detection ground truth was used.

### Local matched resident timings

All successful timed configurations agreed with the native FP32 output, including the competitors after separate weight loading. **Milliseconds per synchronized forward**, median of three fresh-process medians. One instrumented pass checked layer placement followed by two warmups and five samples (15 for nanoGPT). The [resident records](evidence/next/resident.json) include per-run setup, process RSS, individual timings and agreement. Startup includes imports and model placement. We loaded weights with explicit CPU mapping for every runtime, removed the shared RAFT wrapper prefix for the underlying class, and compared networks independently of CLI compatibility. HED appears in the released comparison below.

| Network | Native MPS | Dynamic | Source | mpsify | TorchDevice |
| --- | ---: | ---: | ---: | ---: | ---: |
| nanoGPT, one token | 2.190 | 2.694 | 1.908 | 1.613 | 1.358 |
| RAFT-Stereo, 32 iterations | 607.77 | 608.78 | 604.17 | 604.54 | 571.14 |
| Restormer | 1011.46 | 1011.03 | 1010.32 | 1013.07 | 1010.28 |

Short nanoGPT forwards varied substantially across processes. TorchDevice had the lowest observed nanoGPT and RAFT-Stereo medians. All Restormer medians were within 0.3%. Native MPS measurements here are network controls. No native CUDA results were measured.

### Local operator comparison

[Operator measurements](evidence/next/operators.json) used three processes, three warmups, 12 alternating synchronized calls per path, identical contiguous inputs and matching output layouts. Times below are medians of per-process medians in ms. Attention used contiguous BTHD FP16, including layout conversion for BHSD providers. Noncausal calls were dense. [MPSOps attention 0.6.3](https://github.com/mpsops/mps-flash-attention/tree/41c7e20c86d1b783a4f7bb29c2db7bfe4b758c43) used its direct API and passed FP32 CPU checks (relative L2 below 0.00021). This is distinct from the optional flash-attn-mps package.

| T × H × D | Native SDPA | MetalPort SDPA | MPSOps |
| --- | ---: | ---: | ---: |
| 256 × 4 × 64 causal | 0.576 | 0.548 | 0.740 |
| 1024 × 8 × 64 | 1.650 | 1.668 | 1.678 |
| 2048 × 12 × 128 | 9.581 | 9.517 | 17.193 |

The [MPSOps correlation extension](https://github.com/mpsops/mps-correlation/tree/6dbb38c492d28e048f95f945db53695912cd78a0) built locally, but its Metal library failed at runtime on `bfloat` and `atomic_float`, even for the FP32 entry point. No MPSOps correlation speed is available. The harness divides its channel sum by C to match the channel mean. The other FP32 paths passed the same reference checks with radius four and unit stride.

| C × H × W | Native unfold | Shifted reference | Metal kernel |
| --- | ---: | ---: | ---: |
| 196 × 7 × 16 | 1.113 | 1.957 | 0.472 |
| 96 × 28 × 64 | 5.396 | 3.604 | 0.337 |
| 32 × 112 × 256 | 28.720 | 15.027 | 3.796 |

## Local optimization experiments

These are local tests after v0.13 on the same 32 GB M5. The release and its evidence remain unchanged. [Reproduction notes](experiments/next/bench/README.md) cover the scripts and local asset requirements. The later v0.14 release enables the validated FastWan kernel separately from these experiments.

### Full attention and the fused projection

**The largest reliable short-clip gain came from preserving rounding while combining RMS normalization with rotary encoding.** We used 320×192, 17 native frames, FP16 projections, full attention, 512 query rows, one head at a time, three steps and the same TAEHV decoder. Three prompts had distinct seeds. The held-out clips included a bee on a sunflower and a cyclist passing a picket fence. Each of three rounds rotated the order within each prompt. Times below cover synchronized resident denoising, excluding the text encoder, decoder and export.

| Projection | Median, nine trials | Exact final latents | Exact decoded RGB | Peak MLX |
| --- | ---: | ---: | ---: | ---: |
| Current implementation | 1.261 s | 9/9 | 9/9 | 2.82 GiB |
| Separate Metal rotary kernel | 1.177 s | 9/9 | 9/9 | 2.82 GiB |
| Fused RMSNorm and rotary | 1.178 s | 9/9 | 9/9 | 2.82 GiB |

[All short-clip trials](evidence/next/exact.json) show a 6.6% reduction for fusion. Every frame difference and every inter-frame change difference was zero. The simpler rotary kernel performed similarly. In a separate [full-length 832×480 run](evidence/next/long.json), the fused path reproduced each saved step tensor and the exact encoded MP4 from the paired benchmark. Denoising took 72.52 s and the total after imports was 80.15 s. One later run cannot establish a repeatable speedup against an earlier median. The later [720p comparison](#v014-fused-normalization-and-rotary-encoding) tests the same kernel at the longer shape.

The [original Wan 2.1 1.3B checkpoint](evidence/next/wan-control.json) also reproduced the predicted velocity and decoded one-step estimate exactly at three noise levels for an unseen hummingbird prompt and a 256×192 shape. We alternated the order. This checks another checkpoint in the same architecture. It is a predictor test without classifier-free guidance, not an independent end-to-end quality benchmark.

The first fused implementation changed the order of rounding. It looked close in isolation but the cyclist clip fell to 25.2 dB relative to the dense control. The second version follows [MLX 0.32.5 RMSNorm](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/kernels/rms_norm.metal) by rounding the normalized value to FP16 before scaling. Preventing contraction of the two rotary products into a multiply-add then removed the remaining differences in the tested tensors. See [rounding](evidence/next/rounded.json), [rotary variants](evidence/next/rotate.json), [product rounding](evidence/next/precision.json) and [combined results](evidence/next/separate.json). At 8,192 rows × 1,536 channels, the fused operator took 0.762 ms vs 6.242 ms. Operator gains do not scale directly to full-video gains.

[Experimental dispatch](experiments/next/policy.py) keeps strict execution on the reference. Optimized selection requires the exact signature, exact results, acceptable memory, a held-out check, two independent models, three or more paired trials, a 1.05× median speed ratio and wins in at least two thirds of trials. Experimental selection requires an explicit matching trial. Approximations require separate consent. The [MLX wrapper](experiments/next/norm_rope.py) canonicalizes layouts and keys by device, OS, MLX, operation, scalar semantics, shape, dtype and strides. Unsupported signatures and failed validation return to the reference. [A GPU dispatch check](evidence/next/policy.json) measured 1.805 ms including output validation vs 3.855 ms at 4,096 rows. Direct timings above bypass this guard. No general approval is stored. MLX, compiler, device and architecture changes require new validation.

### Memory, reuse and transfer

- [Resident FastWan](evidence/next/resident-video.json) took 4.765 s for a first request, 1.396 s for its repeat, then 4.665 and 3.219 s for two new prompts. Each figure is a median over three sessions. The one-entry embedding cache helps repeats. New prompts still pay for encoding. These totals end at decoded RGB. The original sampler still creates a fresh random generator for each request.
- Packed QKV alone moved repeated denoising from 1.263 to 1.257 s. Evaluating every second chunk brought it to 1.223 s. Original and packed projections coexisted, adding 424,949,760 bytes and raising the measured MLX peak from 2.82 to 3.21 GiB. All latents and RGB hashes matched. The extra memory and modest gains disfavor a default change.
- Packed FP16 QKV gave identical [MiniLM embeddings](evidence/next/minilm-transfer.json). It preserved [Qwen greedy output](evidence/next/qwen-transfer.json) but changed one prompt's logits by 0.28% relative L2. On [SigLIP vision inputs](evidence/next/vision.json) from three real images, three projected layer outputs were exact. Two of those timings differed by less than 3%. Only the projections were replaced in this vision test.
- [Fixed-capacity KV updates](evidence/next/buffers.json) kept all 32 generated tokens for both prompts. Median generation rose from 290.67 to 293.83 ms at 20 input tokens and from 304.41 to 306.60 ms at 181 tokens. MLX slice updates reserve a logical shape without guaranteeing physical in-place writes.
- Selective W8 feed-forward weights changed one of three Qwen generations. Quantizing all linear weights changed two. Simulated W8A8 changed all three, with 9.7–17.8% relative logit error. The simulation dequantized activations before the matrix product. A separate [signed INT8 Metal kernel](evidence/next/integer.json) used actual INT8 operands, INT32 sums, row scales and checked a NumPy integer reference. On the first query projection it took 0.801 vs 0.482 ms for MiniLM and 0.613 vs 0.205 ms for Qwen. MXFP8 had mixed results. None qualified. The released [FastMetal-QAD comparison](#matched-fastwan-and-fastmetal-qad-video) covers a distinct calibrated checkpoint. No training or recalibration was performed.

### Attention, pruning and interpolation

[Dense operator timings](evidence/next/dense.json) used identical random Q/K/V, synchronized execution and alternating order. With 32,760 keys, 8,192 queries and 12 heads of width 128, one head per call took **129.37 ms**. Two heads took 141.02 ms, all heads 150.19 ms and 512-row tiles 167.22 ms. Metal tensor operations on the M5 Neural Accelerators took 158.53–158.78 ms even with prepacked keys and values. They changed outputs slightly. BF16 attention also changed results and took 133.52 ms. All eight heads together won on a separate 512-token width-64 test. The preferred grouping depends on shape.

[Approximation trials](evidence/next/approx.json) used the same three prompt and seed pairs. Each variant ran once per pair with rotating order. The alternate dense control first reproduced all three short reference clips. Quality checks compare against these exact dense outputs. Short reference clips already showed bright block artifacts near the end of the sailboat and flower scenes. The comparisons measure fidelity to those references and do not certify production quality.

| Change | RGB PSNR range | Finding |
| --- | ---: | --- |
| Keep half of 4×4×4 tiles with learned gate | 7.8–11.7 dB | Altered framing and severe late breakup |
| Same tiles without gate | 7.8–11.4 dB | Similar breakup, slower than dense |
| Keep 60% of keys by token magnitude or temporal change | 7.4–10.3 dB | Changed objects, ghosting and lost detail |
| Reuse step two self-attention in step three | 17.1–21.4 dB | Faster, visible motion and texture changes |
| BF16 self-attention | 20.3–34.1 dB | Largest drift on the cyclist |
| First fused normalization kernel | 25.2–36.2 dB | Rejected in favor of preserving intermediate rounding |

[FastVideo lists FastWan as VSA-capable](https://github.com/hao-ai-lab/FastVideo/blob/main/docs/inference/support_matrix.md). The experimental MLX implementation reloads all 30 learned compression gate matrices and biases from the cached checkpoint, scores pooled tiles per head, gathers selected keys and excludes padded positions. This is a small-shape implementation of [video sparse attention](https://github.com/hao-ai-lab/FastVideo/blob/main/docs/attention/vsa/index.md). The large gather temporaries make it unsuitable for long clips. We have no matched CUDA sparse output to verify parity. These results apply to this implementation, sparsity and shape.

[Pretrained SepConv](evidence/next/interpolation.json) filled eight omitted odd frames in about 0.444 s after warmup. Odd-frame PSNR versus the saved native clips was 25.5–31.7 dB. Sampling only nine frames before interpolation changed the noise shape and the scene, with 7.2–8.6 dB full-clip agreement. These tests preserve the distinction between reconstruction and generating a different clip. The [comparison script](experiments/next/bench/review.py) assembles frames 1, 9 and 15 for each scene. None of these shortcuts is enabled. There is no matched M5 Max, RTX 4090 or RTX 5090 result in this experiment.

## Automatic runner

### Placement overhead

The [placement benchmark](benchmark_placement.py) uses pretrained nanoGPT, batch size one, FP32 and one CPU thread. The native path requests CPU directly. The other paths request CUDA and redirect to the same CPU. The v0.12 column uses the previous wheel's placement implementation inside the current benchmark harness. All paths shared weights and returned exactly equal logits.

**Median milliseconds per forward pass** across 96 timed groups per cell. Lower is better.

| Input tokens | Native PyTorch | v0.12 dynamic | v0.13 dynamic | v0.13 source |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.808 | 0.958 | 0.927 | 0.804 |
| 128 | 8.473 | 8.728 | 8.742 | 8.401 |
| 256 | 15.857 | 16.356 | 16.489 | 15.994 |

**Median overhead relative to native** pairs each measurement with its native control in the same round. Computing the ratio before taking the median explains why the signs can differ from a comparison of the pooled medians above.

| Input tokens | v0.12 dynamic | v0.13 dynamic | v0.13 source |
| ---: | ---: | ---: | ---: |
| 1 | +18.5% | +15.8% | +0.2% |
| 128 | +2.9% | +2.5% | +0.4% |
| 256 | +1.4% | +1.4% | −1.0% |

Three fresh processes each ran 32 rounds after four warmup passes per path. Order rotated and reversed every four rounds. Each group averaged eight, two or one passes for the three lengths, respectively. Timing excluded loading, setup, outer context entry and output comparison. The test used no KV cache. One-token latency says little about sustained generation speed. Another workload was active on the Mac, so treat differences near zero as timing noise.

Dynamic placement covers operations inside dependencies. Source placement limits interception to recognized calls in transformed local Python files. This avoids repeated work on ordinary tensor operations. Keep the dynamic default when device requests originate in installed packages. See [placement options and tuning](SPEED.md), the [summary](evidence/placement/comparison.json) and [run 1](evidence/placement/run-1.json), [run 2](evidence/placement/run-2.json) and [run 3](evidence/placement/run-3.json).

### Compatibility and output quality

Both v0.13 modes reproduced all six v0.12 CPU output hashes, for **12 of 12 matches**. The upstream scripts and weights were unchanged. The first four demos failed on v0.11 at the CuPy import. MetalPort now recognizes those specific implementations and supplies correlation or adaptive separable convolution.

| Pretrained demo | CPU output check |
| --- | --- |
| PWC-Net | Warping reduced mean absolute RGB error from 8.81 to 4.37 |
| LiteFlowNet | Warping reduced mean absolute RGB error from 8.80 to 4.06 |
| UnFlow | Warping reduced mean absolute RGB error from 20.81 to 7.73 |
| SepConv | Grove2 intermediate frame scored 35.54 dB PSNR vs 23.28 dB for frame averaging |
| HED | 480×320 edge map PNG matched v0.11 byte for byte |
| nanoGPT | All 100 sampled characters matched the project's seeded native CPU run |

Flow error compares aligned pixels in the valid region. It measures image alignment on one pair per run. The checks establish regression coverage for pinned examples. Five projects share a maintainer, and the suite has no NVIDIA reference outputs. See [revisions and inputs](REAL_MODELS.md), [v0.12 checks](evidence/real-cpu/results.json) and [v0.13 hashes](evidence/placement/comparison.json).

### M5 checks with the published code

The [v0.12 GPU baseline](evidence/performance/v012-mps.json) passed five demos. Border padding in UnFlow required a [shared sampling route](metalport/warp.py). The rebuilt v0.13 wheel passed all six unchanged demos with [dynamic placement](evidence/dynamic-mps/results.json) and [source placement with tuning](evidence/tuned-mps/results.json). Validation checked actual MPS tensors at layer boundaries, synchronized each project and disabled implicit MPS fallback.

The [CPU and GPU differences](evidence/performance/gpu-accuracy.json) include mean flow endpoint differences below 0.00011 pixels, 35.54 dB interpolation PSNR against the target and two HED pixels differing by one intensity level. Both MPS paths produced the same nanoGPT continuation. The first token logits had 0.0344% relative L2 error against FP32 CPU and agreed on the top token. The sampled CPU continuation differed. See [inputs and interpretation](REAL_MODELS.md).

### Experimental Metal selection

The opt-in `--tune-metal` flag tests eligible kernels for an observed input and shape. It alternates six synchronized timings per candidate and requires at least 1.05× speedup plus numerical agreement. Selection costs time on the first call. The bundled motion candidates cover FP32 correlation and adaptive separable convolution. The optional attention provider requires a newer PyTorch version than this environment provides. The [selection rules](SPEED.md) describe precision limits, cache scope and reference paths. The [direct tests](evidence/kernel-checks.json) recorded first-call cost separately from cached calls. Synthetic calibration plus one result took 36–180 ms per shape, after the direct shader check. The selector retained the reference for a 3×5 filter. SDPA stayed active on PyTorch 2.9.1.

The table reports medians in milliseconds for **operators on real model inputs**, with one warmup and six alternating synchronized trials per path. These are internal calibration measurements. They exclude other layers and do not predict total latency on a single image.

| Model and operation | Input C × H × W or filter | MPS reference | Metal | Ratio |
| --- | --- | ---: | ---: | ---: |
| [PWC-Net correlation](evidence/tuned-mps/pwc.json) | 196 × 7 × 16 | 2.802 | 0.305 | 9.2× |
| PWC-Net correlation | 96 × 28 × 64 | 3.594 | 0.325 | 11.1× |
| PWC-Net correlation | 32 × 112 × 256 | 15.097 | 3.791 | 4.0× |
| [LiteFlowNet correlation](evidence/tuned-mps/liteflownet.json) | 64 × 224 × 512 | 18.294 | 11.127 | 1.6× |
| [UnFlow correlation](evidence/tuned-mps/unflow.json) | 256 × 48 × 160 | 168.491 | 28.161 | 6.0× |
| [SepConv adaptive convolution](evidence/tuned-mps/sepconv.json) | 51 × 51 | 738.262 | 60.604 | 12.2× |

All 12 real motion signatures selected Metal. Largest observed absolute difference against the PyTorch operator was below 7.2 × 10⁻⁷. All 13 calls used the selected path. The small synthetic filter result and the startup cost support keeping tuning opt-in.

## Comparison with other projects

### Running unchanged PyTorch scripts

The most relevant comparison for a CUDA-dependent project is whether the original entry point produces a correct result on the GPU. A tool can redirect device calls successfully and still fail when the project imports a compiled extension.

| Runtime | Documented behavior | Evidence available here |
| --- | --- | --- |
| [MetalPort](COMPATIBILITY.md) | Scoped device redirection and selected replacements for CuPy, FlashAttention, Mamba and MMCV. Single-device inference with implicit MPS fallback disabled. | Six unchanged CPU and GPU demos with two placement modes. See the [output checks](#compatibility-and-output-quality). |
| [mpsify](https://github.com/rgabhi2526/mpsify) | Patches PyTorch, reports CUDA available, handles single-device DataParallel and pinned memory, and reports CPU fallbacks. Its default AMP behavior can change precision. | The project reports pretrained model checks including ResNet and DistilBERT. We compared source checkers below. |
| [TorchDevice](https://github.com/unixwzrd/TorchDevice) | Hooks PyTorch on import, redirects between CUDA, MPS and CPU, and handles additional APIs such as streams and events. | Matched HED forward below. Other demos have separate dependencies. |

#### Matched HED inference on MPS

All five paths produced identical FP32 tensors. The spread in median latency was 0.053 ms, too small to identify a meaningful winner. The comparison uses the pinned HED class, weights and 480×320 input. Only the compatibility CLI tests above execute its entire script. This benchmark isolates the resident network forward.

| Runtime | Median setup, s | Median forward, ms | Default factory device |
| --- | ---: | ---: | --- |
| PyTorch MPS | 0.413 | 20.520 | CPU |
| MetalPort dynamic | 0.418 | 20.504 | CPU |
| MetalPort source | 0.417 | 20.510 | CPU |
| [mpsify](https://github.com/rgabhi2526/mpsify/tree/3514a37cbecaf533e663fd4926306c1afc80ebc5) | 0.415 | 20.478 | CPU |
| [TorchDevice](https://github.com/unixwzrd/TorchDevice/tree/8314b79d78822817e3db2931bdd035d1526296cc) | 0.505 | 20.530 | MPS |

[Raw runs](evidence/performance/hed-mps.json) include the 15 individual timings in each of three interleaved fresh processes per runtime, peak process RSS and convolution shapes. Rows use the median of the three process medians. Setup starts before importing torch and ends after placement, excluding interpreter launch and the first forward. One instrumented pass checked inputs, parameters, 19 convolution outputs and final output, followed by four warmups. Every timed forward synchronized the original PyTorch MPS backend. Implicit CPU fallback was disabled before importing torch for all paths. mpsify normally enables fallback when unset and disables CUDA AMP by default. TorchDevice redirects default allocations. HED uses FP32 throughout this test.

To repeat, populate the [pinned cache](REAL_MODELS.md), review and place the linked checkouts at `.cache/compare/mpsify` and `.cache/compare/TorchDevice`. Run `python benchmark_hed.py --out replay-hed`. The [harness](benchmark_hed.py) adds each checkout to its own worker's import path.

In a [saved source scan](evidence/performance/checker-comparison.json), the [mpsify checker](https://github.com/rgabhi2526/mpsify/blob/3514a37cbecaf533e663fd4926306c1afc80ebc5/mpsify/_doctor.py) flagged the FlashAttention sample and returned success for all four CuPy extension files. MetalPort v0.12 identified an adapter for each of the five files. The check used the original mpsify library list in isolation. Its runtime was never activated during the scan, so this result says nothing about its ability to execute the four extensions. File names in the record refer to the [pinned manifest](real.lock.json) or the repository examples.

### Optical flow operator on the same M5 CPU

The [upstream PWC-Net PyTorch implementation](https://github.com/sniklaus/pytorch-pwc/blob/4a92963e4059d7e57b08244ada7cc2e34234fde0/correlation/correlation_native.py) provides an independent baseline for MetalPort's correlation adapter. It is a later implementation than the CuPy demo in the compatibility suite. These [three saved trial sets](evidence/performance/correlation-cpu.json) compare one operator in milliseconds per call.

| Channels × height × width | Upstream eager | Upstream compiled | MetalPort v0.12 | MetalPort time vs compiled |
| --- | ---: | ---: | ---: | ---: |
| 196 × 7 × 16 | 1.197 | 0.540 | 0.965 | 78.7% longer |
| 96 × 28 × 64 | 10.462 | 4.581 | 3.664 | 20.0% shorter |
| 32 × 112 × 256 | 75.455 | 38.562 | 28.025 | 27.3% shorter |

Each row uses synthetic FP32 inputs, batch one, radius four, stride one and 81 output channels. Three fresh processes each performed three warmup calls and 12 timed calls per path with rotating order. These are pooled medians with one CPU thread, excluding compilation. Another workload was active. The largest absolute difference from eager PyTorch was below 3 × 10⁻⁷. The smallest shape favored compiled PyTorch in all three processes. These CPU timings cannot predict the best Metal kernel.

### Matched FastWan and FastMetal-QAD video

Median prompt-to-video latency was **88.46 s vs 120.30 s** on this Mac. The specialized FastWan runner finished 26.5% sooner, or 1.36× the throughput. Denoising took 17.9% less time. The [three pairs](evidence/performance/fastmetal-paired.json) ran in fresh processes, alternating which runner went first. Each produced 81 distinct frames at 832×480 and 16 fps, 5.0625 seconds. Each pipeline repeated its own encoded SHA-256 across runs.

| Pipeline | Total trials, s | Denoise trials, s | Median decode and export, s | MLX denoise peak | Median peak RSS |
| --- | --- | --- | ---: | ---: | ---: |
| MetalPort FastWan | 96.21, 88.46, 82.11 | 75.86, 75.39, 74.64 | 3.62 | 3.78 GiB | 11.25 GiB |
| FastMetal-QAD | 132.12, 119.72, 120.30 | 93.48, 91.88, 91.49 | 17.71 | 3.70 GiB | 20.59 GiB |

Both used the sailboat prompt, seed 108, full attention, three DMD steps, the same local tokenizer and UMT5 weights, and TAEHV without interpolation, upscaling, prompt caching or prompt enhancement. The [upstream runner](https://github.com/hao-ai-lab/FastVideo/blob/4c41c999980f4597d768342d5be3dd7dcd5d25b9/examples/inference/basic/mlx_wan_prompt_to_video.py) supports this test size, which differs from the [QAD training shape](https://huggingface.co/FastVideo/FastMetal-1.3B-QAD). See [replay instructions](RUNNERS.md#replay-the-comparison-with-fastmetal-qad).

Times use each runner's internal clock after imports through MP4 export. They include text encoding and model loading. OS file caching was uncontrolled. MetalPort saves step checkpoints. The two runners use different loading strategies and video encoders. RSS includes mapped files and CPU memory. MetalPort recorded process high-water marks through export and the upstream run used child process resource usage at exit. RSS and MLX memory overlap.

**Visual review.** At frames 0, 20, 40, 60 and 80, FastMetal kept a single boat in view with a distinct wake. FastWan showed a closer boat, foreground rails and part of a second sail crossing the frame. The lower FastWan time does not establish equal quality. FastWan uses FP16 weights and a streamed FP16 decoder. FastMetal uses an INT8 distilled checkpoint and a parallel FP32 decoder. Text handling and re-noising also differ. This comparison cannot isolate an attention kernel or a precision effect.

### Published GPU results

The projects below target individual operators, CUDA translation or a specific video pipeline. Each uses a different baseline.

| Project | Reported result | Scope |
| --- | --- | --- |
| [MPSOps](https://github.com/mpsops/mps-flash-attention) | 1.8× average attention speedup over SDPA across its tested configurations | Attention only. Its [correlation package](https://github.com/mpsops/mps-correlation) is also relevant to optical flow. |
| [flash-attn-mps](https://github.com/SuperMarioYL/flash-attn-mps) | 1.19–4.33× over the earlier SDPA path on M1 Max | Attention only. Requires PyTorch 2.14 or newer. |
| [CuMetal](https://github.com/Lulzx/cuda-metal/blob/main/docs/matmul-performance.md) | 99.8% of direct MPS throughput through cuBLAS routing and 40.1% with a translated tiled kernel | M4 Pro, FP32 matrix multiplication at 4096³. No model inference is included. |

For video, [Hao AI Lab's FastMetal-QAD tables](https://haoailab.com/blogs/fastmetal/) and the [local FastWan run](evidence/performance/fastwan-480p.json) use 832×480 output, 81 frames, three denoising steps and a lightweight decoder.

| Video pipeline | Device | Time | Peak MLX allocation |
| --- | --- | ---: | ---: |
| MetalPort FastWan FP16, dense | M5 MacBook Pro, 32 GB | 112.64 s after imports | 3.78 GiB |
| FastMetal-QAD INT8, baseline | M5 MacBook Air, 24 GB | 156.2 s | 3.70 GiB |
| FastMetal-QAD INT8, interpolated | M5 MacBook Air, 24 GB | 58.2 s | 2.71 GiB |
| FastMetal-QAD INT8, dense | M4 Max, 36 GB | 110.14 s | 3.87 GiB |

The M5 Air figures average repeated runs. The historical local figure is a single render from before the paired study. The interpolated mode synthesizes intermediate frames, reducing diffusion work. Cooling, checkpoint weights, precision and timing boundaries also differ. Use the paired runs above for the same-machine comparison.

## Language, vision and speech

These earlier specialized tests report **median milliseconds per resident request** after one warmup and five synchronized trials. CPU used four Torch threads. Timing excludes loading, tokenization, preprocessing, transfers at the request boundary and encoding. Speedup divides FP32 MPS latency by selected latency. Model links open trial records.

| Model | Selected policy | CPU FP32 | MPS FP32 | Selected | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| [Qwen2.5-0.5B-Instruct](evidence/port-qwen.json) | MLX 8-bit weights | 256.48 | 160.30 | 46.72 | 3.43× |
| [MiniLM-L6-v2](evidence/port-minilm.json) | FP16 | 3.81 | 6.02 | 2.40 | 2.51× |
| [SigLIP base patch16 224](evidence/port-siglip.json) | FP16, channels last | 100.65 | 33.29 | 11.52 | 2.89× |
| [MobileNetV2 224](evidence/port-classify.json) | Channels last | 20.22 | 6.11 | 5.83 | 1.05× |
| [YOLOS tiny](evidence/port-objects.json) | FP16 linear layers | 55.21 | 33.73 | 32.59 | 1.04× |
| [Depth Anything V2 Small](evidence/port-depth.json) | FP16 linear layers | 263.63 | 129.69 | 117.20 | 1.11× |
| [SegFormer B0](evidence/port-seg.json) | FP16 | 142.04 | 13.11 | 8.17 | 1.60× |
| [Wav2Vec2 base 960h](evidence/port-wav.json) | FP16 convolutions | 100.28 | 44.09 | 33.15 | 1.33× |
| [Whisper tiny.en](evidence/port-whisper.json) | FP32 MPS | 130.59 | 125.34 | 125.34 | 1.00× |
| [MMS-TTS English](evidence/performance/tts.json) | FP16 vocoder | 486.75 | 148.00 | 94.74 | 1.56× |

Inputs included one photo, four captions for SigLIP, four short texts for MiniLM, a short Qwen question and a LibriSpeech utterance for recognition. Qwen and Whisper include greedy generation. Wav2Vec2 ends before CTC decoding. MMS-TTS produced 5.024 seconds of audio with CPU text and flow stages. Its first call took 4.87 seconds, illustrating how warm timings can understate interactive latency.

The [model runner](port_models.py) checks numerical and task agreement and favors FP32 MPS when within 3% of the fastest passing candidate. Small gains such as 1.04× can reflect noise. The [additional input checks](evidence/performance/validation.json) show why each model needs its own quality test.

- Qwen matched the CPU greedy tokens on the additional prompt despite a 1.63% relative L2 difference in next-token logits. The speedup includes a framework change and weight quantization.
- Full FP16 changed the detection set and produced about 33% relative error on depth. Restricting FP16 to linear layers passed both checks.
- [Whisper failed an additional FP16 check](evidence/performance/whisper-rejected.json) with repeated punctuation. The selected path retains FP32.

## Mamba

The [Mamba-130M runner](mamba_lm.py) fuses the recurrent update and gating on Metal and projects only the last position to vocabulary logits. The eager path projects every position before selecting the last one. Both changes contribute to the speedup.

| Prefill tokens | CPU ms | Eager MPS ms | Tuned ms | Speedup vs MPS |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 477.42 | 11.14 | 7.73 | 1.44× |
| 128 | 606.45 | 86.25 | 16.68 | 5.17× |

After one warmup, medians used three CPU and eager trials and five tuned trials. The longer input repeated the short prompt. Both cases matched the CPU top token with relative logit error below 0.000003. In a separate 16-token greedy test, caching state reduced the remaining 15 updates from 95.15 to 74.11 ms with identical tokens. See the [prefill and decode record](evidence/mamba-lm.json).

## FastWan

### v0.14 fused normalization and rotary encoding

**FastWan took 19 min 11 s to generate 10 seconds of 720p video, saving 15.8 seconds (1.4%) against a fresh run with fusion disabled.** The two files matched byte for byte. This is one full run per path on a 10-core Apple M5 with 32 GB of unified memory, macOS 26.6.2, MLX 0.32.5 and PyTorch 2.9.1. The fused run came first. We ran a paired block benchmark between the two renders.

| Implementation | Step 1000 (s) | Step 757 (s) | Step 522 (s) | Denoising (s) | Total after imports (s) | MLX peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Fresh reference](evidence/performance/fastwan-720p-reference.json) | 377.85 | 379.89 | 380.10 | 1137.84 | 1166.36 | 4.89 GiB |
| [Fused](evidence/performance/fastwan-720p-fused.json) | 372.06 | 374.05 | 375.24 | 1121.35 | 1150.57 | 4.89 GiB |

The [comparison record](evidence/performance/fastwan-720p-pair.json) lists reference first in each pair. The same sailboat prompt, seed 108, checkpoint, FP16 projections, dense attention, TAEHV and H.264 settings produced 161 native frames trimmed to 160 at 16 fps. All three FP32 latent tensors were bit-identical. All 160 decoded RGB frames matched. The encoded files shared SHA-256 `2b53b8c8791cde955e89fc7d1157f0eb4fd6eaf86eee47e3c37ca19b779e6f45`. The kernel handled 19 chunks per projection including the final 144 tokens, for 3,420 calls across 30 layers and three steps. The full render timings include text encoding, model loading, checkpoint writes, decoding and export. The candidate ran with explicit fusion during development. Automatic selection adds a small one-time device and rounding check outside the stage timer.

The [paired block test](evidence/performance/fastwan-720p-replay.json) replayed the first complete 147,600-token transformer block with the same inputs and weights. After one warmup per path, the fused kernel won four of four alternating pairs. Median time dropped from 12.820 to 12.568 seconds (2.0%). Every output hash matched. The [older render](evidence/performance/fastwan-720p.json) also [matched exactly](evidence/performance/fastwan-720p-fusion-check.json). The fused run took 15.3% less time than that older 22 min 38 s run. Timing varied across sessions. Use the fresh pair and block timings to judge the change.

The [new kernel](metalport/mlx_rotary.py) keeps FP16 rounding before weight scaling and rounds the rotary products separately to FP32. The default applies to the tested M5 stack with dense one-head attention, 8,192-row chunks and compatible inputs. Other configurations retain the previous implementation. See the [runner guide](RUNNERS.md#fastwan-video-generation) for controls and reproduction. This changes the specialized FastWan runner only.

A separate [default-path check](evidence/performance/fastwan-480p-default-check.json) ran the staged code at 832×480 without a fusion flag. It recorded all 720 expected calls, reproduced the three saved latents and matched all 81 frames and the encoded file. This checks automatic selection and output equality. The [wheel verification](evidence/metalport-0.14.0-wheel.json) covers the installed package separately.

### Earlier dense attention layout tests

FastWan 1.3B used the same sailboat prompt, seed 108, three denoising steps, 16 fps and TAEHV decoding. The optimized layout evaluates one attention head at a time with 8,192 query rows per chunk. Every query still attends to all keys. No interpolation or upscaling was used.

| Output | Reference denoise | Optimized denoise | Total after imports | Including imports | Peak MLX allocation |
| --- | ---: | ---: | ---: | ---: | ---: |
| [832×480, 81 frames](evidence/performance/fastwan-480p.json) | 113.25 s | 92.49 s | 112.64 s | 117.87 s | 3.78 GiB |
| [1280×720, 160 frames](evidence/performance/fastwan-720p.json) | 1,381.16 s | 1,321.84 s | 1,358.30 s | 1,361.76 s | 4.89 GiB |

Totals include loading, text encoding, denoising, decoding and video encoding. MLX peak allocation excludes other frameworks and process memory. The 720p run generated 161 frames and retained 160 for exactly 10 seconds. All 160 encoded frames were distinct. Denoising accounted for 97.3% of the total after imports.

**These are individual renders.** Two [standard 480p runs](evidence/performance/fastwan-480p-references.json) took 102.90 and 141.79 seconds after imports. The optimized run fell between them. More paired trials are needed to estimate the end-to-end gain.

The [480p comparison](evidence/fastwan-480p-head1-dense-check.json) and [720p comparison](evidence/fastwan-720p-10s-head1-dense-check.json) found exact agreement at all three saved latent steps. The encoded files matched with the same lightweight decoder. At 720p the reference video came from decoding saved latents again. The comparison isolates the attention layout and leaves the quality tradeoff of TAEHV versus the larger decoder open.

A [separate interleaved test](evidence/performance/fastwan-blocks.json) timed one transformer block four times per layout. Median latency fell from 0.906 to 0.814 seconds at 32,760 tokens and from 15.769 to 13.115 seconds at 147,600 tokens. Outputs matched exactly. The 16.8% reduction for the larger block applies only to that block.

## Upscaling and 3D

| Workload | Baseline | Tuned | Quality check |
| --- | ---: | ---: | --- |
| [BasicVSR++ 4×, REDS4](evidence/performance/reds4.json) | 133.81 ms/frame | 97.20 ms/frame | RGB PSNR 32.3853 dB on both paths |
| [TripoSR, horse](evidence/performance/triposr.json) | 4.310 s | 1.436 s | 99.903% occupancy IoU |
| [TripoSR, hamburger](evidence/performance/triposr.json) | 4.317 s | 1.436 s | 99.959% occupancy IoU |
| [FCGF, 15,953 source points](evidence/performance/fcgf.json) | 37.25 ms | 16.04 ms | 415 registration inliers vs 412 for FP32 at 5 cm |

- BasicVSR++ processed four 100-frame sequences from 320×180 to 1280×720. The paired comparison used the earlier prototype and fast mode. Throughput rose from 7.47 to 10.29 frames/s. Each sequence had one synchronized pass per mode after warmup, alternating order across sequences. Timing excludes decoding, readback, scoring and encoding. RGB scores use uncropped 8-bit frames.
- TripoSR compares direct FP32 MPS sampling with the optimized path at 256³. Three alternating warm trials included encoding, density, mesh extraction and coloring, excluding input preparation, mesh readback and export. Occupancy overlap compares against the direct path.
- FCGF used two warmups and seven trials. Medians include voxelization, neighborhood maps and the feature network. The baseline used CPU maps and FP32 MPS gather. The tuned path used Metal maps and FP16 computation. Registration time is separate.

## Reproduction

From the repository root, review the [pinned upstream projects](real.lock.json) and [validation procedure](REAL_MODELS.md) before downloading and executing third-party code. Use fresh output directories.

```sh
python -m pip install '.[validation]'
python -m pip wheel --no-deps . -w dist
python validate_real.py --fetch --device cpu --wheel dist/metalport-0.13.0-py3-none-any.whl --out replay-dynamic
python validate_real.py --device cpu --placement source --wheel dist/metalport-0.13.0-py3-none-any.whl --out replay-source
```

Compare each model's `output_sha256` with the [baseline](evidence/real-cpu/results.json). To reproduce placement timing, follow [the benchmark instructions](SPEED.md) with the original v0.12 wheel and run three fresh processes. The benchmark verifies the historical wheel hash.

For specialized workloads, use the [runner setup and checkpoint instructions](RUNNERS.md). For example, after preparing the FastWan weights, run the following commands with a fresh name. Add `--standard-attention` to a separate run for the reference layout.

```sh
python fastwan_long.py --name replay-720p --width 1280 --height 720 --frames 160 --fps 16 --seed 108 --tiny
python check_fastwan_long.py outputs/replay-720p.mp4
```

The linked JSON files preserve measurements and selected checks. Some historical experiments require external fixtures or earlier harnesses. The repository excludes checkpoints and generated media. For new comparisons, record software versions, input sizes, precision, warmups and fallback behavior. Synchronize GPU work before stopping each timer and report cold startup separately from resident inference.
