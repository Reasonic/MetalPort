# Third-party notices

The top-level MIT license covers original MetalPort work. The following components retain upstream notices.

| Files | Upstream project | Notice |
| --- | --- | --- |
| `metalport/gguf/`, `validation/gguf/`, `validation/rust_layer/` and GGUF integration tests | [llama.cpp b13044](https://github.com/ggml-org/llama.cpp/tree/b13044), The ggml authors. The optional builder patches a local source copy. The wheel excludes the upstream executables, libraries and model weights. | [MIT](LLAMA-CPP-LICENSE) |
| `metalport/mlx_dense.metal`, `metalport/mlx_dense.py`, `metalport/mlx_q4.py`, `metalport/mlx_fusion.py`, `metalport/mlx_adapter*.metal` | [MLX](https://github.com/ml-explore/mlx), Apple Inc. Dense attention and low-rank projections use MLX NAX tile operations. The kernels compile against the headers in the installed MLX package. | [MIT](MLX-LICENSE) |
| `basicvsr.py` | [BasicVSR++](https://github.com/ckkelvinchan/BasicVSR_PlusPlus/tree/bbd417c6ac3b995148e98960f4b7458900774889), OpenMMLab. The port replaces the MMCV dependency and changes device and cache handling. | [Apache-2.0](BasicVSR-LICENSE) |
| `fcgf.py` | [FCGF](https://github.com/chrischoy/FCGF), Chris Choy and Jaesik Park | [MIT](FCGF-LICENSE) |
| `triposr.py` | [TripoSR](https://github.com/VAST-AI-Research/TripoSR), adapted for inference | [MIT](TripoSR-LICENSE) |
| `wan_tiny.py` | [TAEHV](https://github.com/madebyollin/taehv/tree/9055eee0391548d1787938d040a161cbe396bf98), Ollin Boer Bohan. Streaming MLX implementation for the Wan decoder. | [MIT](TAEHV-LICENSE) |

The model scripts, checkpoints and sample inputs referenced in [real.lock.json](real.lock.json) and [ports.lock.json](ports.lock.json) are downloaded separately. Consult their respective authors' terms before use or redistribution. The MetalPort license does not grant rights to those assets.

## Ideas and comparisons

Drafting with DFlash2 follows a published method: DFlash (Chen, Liang and Liu) and DFlash 2 (Inco AI). [Credits and licences](docs/DFLASH2.md#source-and-licence). MetalPort ships no draft weights.

The documentation also compares MetalPort with other engines, among them [Splash](https://github.com/incoai/splash) (Apache-2.0), [Inferrax](https://github.com/erfanzar/inferrax) (MIT), [uzu](https://github.com/trymirai/uzu) (MIT) and [MLX](https://github.com/ml-explore/mlx) (MIT). Two notes describe parts of the public source of [Splash 1.9.1](docs/SPLASH_DENSE.md) and [Inferrax](docs/INFERRAX_DENSE.md), with links to the originals. Parts of the design of MetalPort's own engine were also informed by a written description of the public source of Splash 1.9.3, which held no code: [How it was designed](docs/NATIVE_ENGINE.md#how-it-was-designed). No code of Splash, Inferrax or uzu was imported into MetalPort. The benchmark driver `benchmarks/comparison/inferrax_ids.rs` calls Inferrax's public interface.
