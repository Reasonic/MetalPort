"""Write a tiny Muse-shaped target and a DFlash2 draft for it. Made-up weights, no download, CPU only.

The target mostly follows a fixed successor map over seven words. Random attention and dense layers bend it, so the next
token depends on the text before it. The draft knows the map only. It is right often, not always.
Both use a sliding window of 32 tokens, so a short test already wraps the cache. A last argument sets another window.
The word half in place of start stores the target's layers as FP16.
"""
import sys

import numpy as np

DIM, HEADS, KV, HEAD, FF, LAYERS, WORDS, TOPK, RANK, GROUP, BLOCK = 64, 4, 2, 16, 128, 4, 7, 7, 16, 16, 16
BENT = 1.2       # size of what each target layer adds


def vocabulary():
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    chars, n = {b: chr(b) for b in keep}, 0
    for b in range(256):
        if b not in chars:
            chars[b], n = chr(256 + n), n + 1
    tokens = [chars[b] for b in range(256)] + ["ab", "<|start|>", "<|end|>", "<|mask|>"]
    return tokens, [1] * 257 + [3] * 3


def common(w, tokens, kinds, start=False, template=None):
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("default")
    w.add_token_list(tokens)
    w.add_token_types(kinds)
    w.add_token_merges(["a b"])
    w.add_bos_token_id(257)
    w.add_eos_token_id(258)
    w.add_mask_token_id(259)
    w.add_add_bos_token(start)
    w.add_chat_template(template or ("{{ bos_token }}" if start else "") + "{% for m in messages %}ab{{ m['content'] }}{% endfor %}")


def write_script(gguf, target, template, script, special=()):
    """A target that recites a script. The chat template is a real one, so the answer can use that model's own markup.

    script lists [piece, next piece] pairs. The first piece is the last byte of the prompt. Every piece is one token, and
    the tokenizer cannot make the longer ones from plain text, so the prompt never contains them. Layers add nothing.
    """
    tokens, kinds = vocabulary()
    tokens, kinds = tokens[:256] + ["ab", *special], [1] * 257 + [3] * len(special)
    letters = dict(zip(range(256), tokens))

    def spelled(piece):
        return piece if piece in special else "".join(letters[b] for b in (bytes.fromhex(piece[2:]) if piece.startswith("0x") else piece.encode()))

    pairs = [(spelled(a), spelled(b)) for a, b in script]
    for piece in (x for pair in pairs for x in pair):
        if piece not in tokens:
            tokens.append(piece); kinds.append(1)
    n, dim = len(tokens), max(DIM, 2 * (len(pairs) + 1))
    dim += dim % 2
    embd, head = np.zeros((n, dim), "f4"), np.zeros((n, dim), "f4")
    embd[:, 0] = 4
    for i, (a, b) in enumerate(pairs, 1):
        embd[tokens.index(a)] = 0
        embd[tokens.index(a), i] = 4
        head[tokens.index(b), i] = 2
    w = gguf.GGUFWriter(target, "muse-glimmer")
    w.add_block_count(1); w.add_context_length(4096); w.add_embedding_length(dim); w.add_feed_forward_length(8)
    w.add_head_count(1); w.add_head_count_kv(1); w.add_key_length(HEAD); w.add_value_length(HEAD)
    w.add_rope_freq_base(1e4); w.add_layer_norm_rms_eps(1e-5)
    w.add_float32("muse-glimmer.final_logit_softcapping", 20.0); w.add_float32("muse-glimmer.logit_scale", 1.0)
    w.add_sliding_window(2048); w.add_array("muse-glimmer.attention.sliding_window_pattern", [True])
    w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre("default"); w.add_token_list(tokens); w.add_token_types(kinds); w.add_token_merges(["a b"])
    start, end = tokens.index(special[0]), tokens.index(special[1])
    w.add_bos_token_id(start); w.add_eos_token_id(end); w.add_eot_token_id(end); w.add_add_bos_token(True); w.add_chat_template(template)
    w.add_tensor("token_embd.weight", embd); w.add_tensor("output.weight", head); w.add_tensor("output_norm.weight", np.ones(dim, "f4"))
    for name, shape in dict(attn_q=(HEAD, dim), attn_k=(HEAD, dim), attn_v=(HEAD, dim), attn_gate=(HEAD, dim), attn_output=(dim, HEAD), ffn_gate=(8, dim),
                            ffn_up=(8, dim), ffn_down=(dim, 8), attn_norm=(dim,), ffn_norm=(dim,), post_attention_norm=(dim,), post_ffw_norm=(dim,),
                            attn_q_norm=(HEAD,), attn_k_norm=(HEAD,)).items():
        w.add_tensor(f"blk.0.{name}.weight", np.zeros(shape, "f4"))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def write(gguf, target, draft, seed=1, known=6, start=False, template=None, window=32, half=False):
    rng = np.random.default_rng(seed)
    tokens, kinds = vocabulary()
    n = len(tokens)

    def noise(*shape, scale=1.0):
        return (rng.standard_normal(shape) * scale / np.sqrt(shape[-1])).astype("f4")

    ones = np.ones
    follow = rng.permutation(WORDS)             # word i is followed by word follow[i]
    # Coordinate 0 is the same for every token. It keeps all other words out of the answer.
    embd = noise(n, DIM, scale=np.sqrt(DIM)) * 0.5
    embd[:WORDS] = 0
    embd[np.arange(WORDS), 1 + np.arange(WORDS)] = 4
    embd[:, 0] = 4
    head = np.zeros((n, DIM), "f4")
    head[:, 0] = -4
    head[:WORDS, 0] = 0
    head[follow, 1 + np.arange(WORDS)] = 2

    w = gguf.GGUFWriter(target, "muse-glimmer")
    w.add_block_count(LAYERS); w.add_context_length(4096); w.add_embedding_length(DIM); w.add_feed_forward_length(FF)
    w.add_head_count(HEADS); w.add_head_count_kv(KV); w.add_key_length(HEAD); w.add_value_length(HEAD)
    w.add_rope_freq_base(1e4); w.add_layer_norm_rms_eps(1e-5)
    w.add_float32("muse-glimmer.final_logit_softcapping", 20.0); w.add_float32("muse-glimmer.logit_scale", 1.0)
    w.add_sliding_window(window); w.add_array("muse-glimmer.attention.sliding_window_pattern", [i % 4 != 3 for i in range(LAYERS)])
    common(w, tokens, kinds, start, template)
    w.add_tensor("token_embd.weight", embd)
    w.add_tensor("output.weight", head)
    w.add_tensor("output_norm.weight", ones(DIM, "f4"))
    for i in range(LAYERS):
        bend = noise(DIM, scale=np.sqrt(DIM)) * BENT
        bend[0] = 0
        for name, value in {
            "attn_q": noise(HEADS * HEAD, DIM), "attn_k": noise(KV * HEAD, DIM), "attn_v": noise(KV * HEAD, DIM),
            "attn_gate": noise(HEADS * HEAD, DIM), "attn_output": noise(DIM, HEADS * HEAD),
            "ffn_gate": noise(FF, DIM), "ffn_up": noise(FF, DIM), "ffn_down": noise(DIM, FF),
            "attn_norm": ones(DIM, "f4"), "ffn_norm": ones(DIM, "f4"), "post_attention_norm": bend, "post_ffw_norm": bend[::-1] * (np.arange(DIM) > 0),
            "attn_q_norm": ones(HEAD, "f4"), "attn_k_norm": ones(HEAD, "f4"),
        }.items():
            w.add_tensor(f"blk.{i}.{name}.weight", np.ascontiguousarray(value, "f2" if half and np.ndim(value) == 2 else "f4"))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

    w = gguf.GGUFWriter(draft, "dflash")
    taps = [1, 2, 3]
    w.add_block_count(2); w.add_context_length(4096); w.add_embedding_length(DIM); w.add_feed_forward_length(FF)
    w.add_head_count(HEADS); w.add_head_count_kv(KV); w.add_key_length(HEAD); w.add_value_length(HEAD)
    w.add_rope_freq_base(1e4); w.add_layer_norm_rms_eps(1e-5); w.add_bool("dflash.attention.causal", False)
    for key, value in dict(block_size=BLOCK, conv_kernel_size=2, conv_group_size=GROUP, selector_rank=RANK, selector_top_k=TOPK).items():
        w.add_uint32("dflash." + key, value)
    w.add_array("dflash.target_layers", taps)
    w.add_sliding_window(window); w.add_array("dflash.attention.sliding_window_pattern", [True, True])
    common(w, tokens, kinds, start, template)
    before = np.zeros((n, RANK), "f4")
    before[np.arange(WORDS), np.arange(WORDS)] = known
    after = np.zeros((n, RANK), "f4")
    after[follow, np.arange(WORDS)] = 1
    gate = np.zeros((RANK, DIM), "f4")
    gate[:, 0] = 1
    w.add_tensor("selector_hidden.weight", gate)
    w.add_tensor("selector_predecessor.weight", before)
    w.add_tensor("selector_successor.weight", after)
    w.add_tensor("fc.weight", noise(DIM, DIM * len(taps)))
    w.add_tensor("enc.output_norm.weight", ones(DIM, "f4"))
    w.add_tensor("output_norm.weight", ones(DIM, "f4"))
    for i in range(2):
        for kind in ("attn", "ffn"):
            base = np.zeros((2, 2, DIM), "f4")
            base[:, 0] = 1
            w.add_tensor(f"blk.{i}.{kind}_conv_base", base + noise(2, 2, DIM, scale=.5))
            w.add_tensor(f"blk.{i}.{kind}_conv_proj.weight", noise(4 * DIM // GROUP, DIM, scale=.1))
        for name, value in {
            "attn_q": noise(HEADS * HEAD, DIM), "attn_k": noise(KV * HEAD, DIM), "attn_v": noise(KV * HEAD, DIM),
            "attn_output": noise(DIM, HEADS * HEAD), "ffn_gate": noise(FF, DIM), "ffn_up": noise(FF, DIM), "ffn_down": noise(DIM, FF),
            "attn_norm": ones(DIM, "f4"), "ffn_norm": ones(DIM, "f4"), "attn_q_norm": ones(HEAD, "f4"), "attn_k_norm": ones(HEAD, "f4"),
        }.items():
            w.add_tensor(f"blk.{i}.{name}.weight", value)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, sys.argv[1])
    from pathlib import Path
    import gguf
    if sys.argv[2] == "script":         # script OUT.gguf TEMPLATE.jinja JSON: {"script": [[a, b], ...], "special": [start, end, ...]}
        import json
        write_script(gguf, sys.argv[3], Path(sys.argv[4]).read_text(), **json.loads(sys.argv[5]))
        raise SystemExit
    write(gguf, sys.argv[2], sys.argv[3], known=float(sys.argv[4]) if len(sys.argv) > 4 else 6, start="start" in sys.argv[5:], half="half" in sys.argv[5:],
          template=Path(sys.argv[6]).read_text() if len(sys.argv) > 6 else None, window=int(sys.argv[7]) if len(sys.argv) > 7 else 32)
