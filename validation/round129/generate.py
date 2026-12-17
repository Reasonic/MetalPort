import hashlib
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

folder = ".cache/ports/qwen"
model = (
    AutoModelForCausalLM.from_pretrained(
        folder,
        local_files_only=True,
        attn_implementation="flash_attention_2",
        dtype=torch.float32,
    )
    .cuda()
    .eval()
)
ids = (
    Tokenizer.from_file(folder + "/tokenizer.json")
    .encode("A train crossed the border before dawn. " * 100 + "What happened next?")
    .ids
)
x = torch.tensor([ids], device="cuda")
out = model.generate(
    x,
    attention_mask=torch.ones_like(x),
    max_new_tokens=32,
    min_new_tokens=32,
    do_sample=False,
    use_cache=True,
    output_logits=True,
    return_dict_in_generate=True,
)
scores = torch.stack(out.logits).cpu()
assert len(scores) == 32 and scores.isfinite().all()
print(
    hashlib.sha256(scores.numpy().tobytes()).hexdigest(),
    out.sequences[0, -32:].tolist(),
)
