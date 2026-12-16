# HunyuanVideo 1.5 lower-storage preflight

[Results](../../evidence/round83/results.json) · [Metadata reader](metadata.py)

The [480p Diffusers checkpoint](https://huggingface.co/hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v/tree/286be7ce72277246578a3e3cc2487e95ddae5bcf) and the [Q4_K_M alternative](https://huggingface.co/jayn7/HunyuanVideo-1.5_T2V_480p-GGUF/tree/6aac325460d2f2cfe49ad8fb71f5ed2e4f1c5e24/480p) have different tensor layouts. The [upstream conversion script](https://github.com/huggingface/diffusers/blob/0219aeedad73d07c381652975579b327836fc77f/scripts/convert_hunyuan_video1_5_to_diffusers.py) expects separate image and text query, key and value projections in the double blocks. The alternate checkpoint packs them. The probe compares shape counts after a hypothetical three-way split. It also rejects a truncated header, invalid magic and uneven projection widths.

```sh
set -e
mkdir -p .cache/round83 evidence/round83
(
cd .cache/round83
gg=jayn7/HunyuanVideo-1.5_T2V_480p-GGUF
full=hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v
g=6aac325460d2f2cfe49ad8fb71f5ed2e4f1c5e24
v=286be7ce72277246578a3e3cc2487e95ddae5bcf
curl -fsSL "https://huggingface.co/api/models/$gg/revision/$g?blobs=true" -o gguf.json
curl -fsSL "https://huggingface.co/api/models/$full/revision/$v?blobs=true" -o full.json
curl -fsSL --range 0-1048575 --max-filesize 1048576 "https://huggingface.co/$gg/resolve/$g/480p/hunyuanvideo1.5_480p_t2v-Q4_K_M.gguf" -o header.bin
curl -fsSL "https://huggingface.co/$full/resolve/$v/transformer/diffusion_pytorch_model.safetensors.index.json" -o index.json
for i in 1 2 3 4 5 6 7; do
    f="diffusion_pytorch_model-0000$i-of-00007.safetensors"
    curl -fsSL --range 0-131071 --max-filesize 131072 "https://huggingface.co/$full/resolve/$v/transformer/$f" -o "$f.head"
done
)
python3 validation/round83/metadata.py
```

Only metadata and capped byte ranges are needed. The script does not execute external code or allocate full tensors. The shape multiset cannot detect a permutation of equal-sized tensors. Actual quantized block decoding, key mapping, scale and shift ordering, precision, memory and end-to-end generation require separate tests.
