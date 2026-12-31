"""Write the DFlash2 draft as a local GGUF. Tokenizer fields come from the target GGUF.

usage: t_draft_convert.py GGUF_PY_DIR TARGET.gguf DRAFT_DIR OUT.gguf [q8]
Same names and types as llama.cpp's own converter in BF16 mode, except that the
small convolution bases are stored as FP32, which is exact. With q8 the large matrices
are stored in 8 bits (Q8_0): 561 instead of 801 MB, and as good on three texts.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

SHA = "9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1"
LAYER = {
    "input_layernorm.weight": "attn_norm.weight", "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight", "self_attn.k_norm.weight": "attn_k_norm.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight", "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
    "attention_conv.base_kernel": "attn_conv_base", "attention_conv.kernel_projection.weight": "attn_conv_proj.weight",
    "mlp_conv.base_kernel": "ffn_conv_base", "mlp_conv.kernel_projection.weight": "ffn_conv_proj.weight",
}
TOP = {
    "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
    "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
    "candidate_selector.successor_codebook": "selector_successor.weight",
    "fc.weight": "fc.weight", "hidden_norm.weight": "enc.output_norm.weight", "norm.weight": "output_norm.weight",
}


def rename(name):
    if name in TOP:
        return TOP[name]
    head, index, rest = name.split(".", 2)
    if head != "layers":
        raise KeyError(name)
    return f"blk.{index}.{LAYER[rest]}"


def read_safetensors(path):
    data = np.memmap(path, np.uint8, "r")
    size = int(data[:8].view("<u8")[0])
    for name, info in json.loads(bytes(data[8:8 + size])).items():
        if name == "__metadata__":
            continue
        if info["dtype"] != "BF16":
            raise ValueError(name)
        a, b = info["data_offsets"]
        yield name, info["shape"], np.array(data[8 + size + a:8 + size + b]).view("<u2")


def widen(bits):
    return (bits.astype("<u4") << 16).view("<f4")


def large(name):
    """The matrices worth storing in 8 bits. The convolutions and the selector stay as they are."""
    return name == "fc.weight" or name.split(".")[-2] in ("ffn_up", "ffn_down", "ffn_gate", "attn_q", "attn_k", "attn_v", "attn_output")


def convert(lib, target, folder, out, small=""):
    if small not in ("", "q8"):
        raise ValueError("The last word can only be q8")
    sys.path.insert(0, str(lib))
    import gguf
    weights = Path(folder) / "model.safetensors"
    if hashlib.file_digest(weights.open("rb"), "sha256").hexdigest() != SHA:
        raise ValueError("Unexpected draft weights")
    c = json.loads((Path(folder) / "config.json").read_text())
    d = c["dflash_config"]
    w = gguf.GGUFWriter(str(out), "dflash")
    w.add_name("Qwen4-35B-A3B-DFlash2")
    w.add_license("apache-2.0")
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0 if small else gguf.LlamaFileType.MOSTLY_BF16)
    w.add_block_count(c["num_hidden_layers"])
    w.add_context_length(c["max_position_embeddings"])
    w.add_embedding_length(c["hidden_size"])
    w.add_feed_forward_length(c["intermediate_size"])
    w.add_head_count(c["num_attention_heads"])
    w.add_head_count_kv(c["num_key_value_heads"])
    w.add_key_length(c["head_dim"])
    w.add_value_length(c["head_dim"])
    w.add_layer_norm_rms_eps(c["rms_norm_eps"])
    w.add_rope_freq_base(float(c["rope_theta"]))
    w.add_rope_dimension_count(c["head_dim"])
    w.add_block_size(d["block_size"])
    w.add_conv_kernel_size(d["conv_kernel_size"])
    w.add_conv_group_size(d["conv_group_size"])
    w.add_selector_rank(d["selector_rank"])
    w.add_selector_top_k(d["selector_top_k"])
    w.add_target_layers([i + 1 for i in d["target_layer_ids"]])
    w.add_sliding_window(c["sliding_window"])
    w.add_sliding_window_pattern([t == "sliding_attention" for t in c["layer_types"]])
    w.add_causal_attention(bool(c["is_causal"]))
    reader = gguf.GGUFReader(str(target))
    for field in reader.fields.values():
        if field.name.startswith("tokenizer.") and "mask_token_id" not in field.name:
            kind = field.types[0]
            sub = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
            w.add_key_value(field.name, field.contents(), kind, sub)
    w.add_mask_token_id(d["mask_token_id"])
    count = 0
    for name, shape, bits in read_safetensors(weights):
        new = rename(name)
        if len(shape) == 1 or new.endswith("_conv_base"):
            w.add_tensor(new, widen(bits).reshape(shape))
        elif small and large(new):
            kind = gguf.GGMLQuantizationType.Q8_0
            w.add_tensor(new, gguf.quants.quantize(widen(bits).reshape(shape), kind), raw_dtype=kind)
        else:
            raw = bits.reshape(shape).view(np.uint8).reshape(*shape[:-1], shape[-1] * 2)
            w.add_tensor(new, raw, raw_dtype=gguf.GGMLQuantizationType.BF16)
        count += 1
    if count != 6 + 15 * c["num_hidden_layers"]:
        raise ValueError(f"{count} tensors")
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    convert(*map(Path, sys.argv[1:5]), *sys.argv[5:])
