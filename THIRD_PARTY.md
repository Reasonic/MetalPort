# Third-party notices

The top-level MIT license covers original MetalPort work. The following components retain upstream notices.

| Files | Upstream project | Notice |
| --- | --- | --- |
| `metalport/mlx_dense.metal`, `metalport/mlx_dense.py`, `metalport/mlx_q4.py`, `metalport/mlx_fusion.py`, `metalport/mlx_adapter*.metal` | [MLX](https://github.com/ml-explore/mlx), Apple Inc. Dense attention and low-rank projections use MLX NAX tile operations. The kernels compile against the headers in the installed MLX package. | [MIT](MLX-LICENSE) |
| `basicvsr.py` | [BasicVSR++](https://github.com/ckkelvinchan/BasicVSR_PlusPlus/tree/bbd417c6ac3b995148e98960f4b7458900774889), OpenMMLab. The port replaces the MMCV dependency and changes device and cache handling. | [Apache-2.0](BasicVSR-LICENSE) |
| `fcgf.py` | [FCGF](https://github.com/chrischoy/FCGF), Chris Choy and Jaesik Park | [MIT](FCGF-LICENSE) |
| `triposr.py` | [TripoSR](https://github.com/VAST-AI-Research/TripoSR), adapted for inference | [MIT](TripoSR-LICENSE) |
| `wan_tiny.py` | [TAEHV](https://github.com/madebyollin/taehv/tree/9055eee0391548d1787938d040a161cbe396bf98), Ollin Boer Bohan. Streaming MLX implementation for the Wan decoder. | [MIT](TAEHV-LICENSE) |

The model scripts, checkpoints and sample inputs referenced in [real.lock.json](real.lock.json) and [ports.lock.json](ports.lock.json) are downloaded separately. Consult their respective authors' terms before use or redistribution. The MetalPort license does not grant rights to those assets.
