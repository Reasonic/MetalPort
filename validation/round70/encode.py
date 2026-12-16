"""Independent, full-length CPU Transformers control for the stored conditioning."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
from diffusers import WanPipeline
from transformers import T5TokenizerFast,UMT5EncoderModel
from safetensors.torch import load_file,save_file

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round70'
DATA=ROOT/'.cache/wan'
OLD=ROOT/'outputs/round51'


@torch.inference_mode()
def run():
    torch.set_num_threads(6)
    meta=json.loads((OLD/'encode.json').read_bytes())
    with (DATA/'text_encoder/model.safetensors').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==meta['text_sha256']
    assert hashlib.sha256((OLD/'context.safetensors').read_bytes()).hexdigest()==meta['context_sha256']
    old=load_file(str(OLD/'context.safetensors'))['context'].float()
    tokenizer=T5TokenizerFast.from_pretrained(DATA/'tokenizer',local_files_only=True)
    t=perf_counter()
    encoder=UMT5EncoderModel.from_pretrained(DATA/'text_encoder',local_files_only=True,
        use_safetensors=True,dtype=torch.float16,low_cpu_mem_usage=True).eval()
    setup=perf_counter()-t
    print('loaded',setup,flush=True)
    # Keep the original stack, mask construction and relative-position code.
    # Each lookup is exact at checkpoint precision. Expand just the active block.
    encoder.shared.register_forward_hook(lambda m,args,v:v.float())
    encoder.encoder.final_layer_norm.float()
    def cast(block,args):
        block.float()
    def release(block,args,out):
        block.to('meta')
    for block in encoder.encoder.block:
        block.register_forward_pre_hook(cast)
        block.register_forward_hook(release)
    t=perf_counter()
    ctx=WanPipeline._get_t5_prompt_embeds(SimpleNamespace(tokenizer=tokenizer,text_encoder=encoder),
        prompt=[meta['prompt'],meta['negative']],max_sequence_length=512,
        device=torch.device('cpu'),dtype=torch.float32)
    duration=perf_counter()-t
    assert ctx.shape==old.shape==(2,512,4096) and ctx.is_cpu and ctx.isfinite().all()
    assert torch.equal(ctx.ne(0).any(-1),old.ne(0).any(-1))
    dest=OUT/'context.safetensors'
    save_file({'context':ctx.contiguous()},str(dest))
    diff=(ctx-old).flatten(1)
    summary=dict(setup_s=setup,encode_s=duration,old_sha=meta['context_sha256'],
        new_sha=hashlib.sha256(dest.read_bytes()).hexdigest(),weights=meta['text_sha256'],
        tokens=ctx.ne(0).any(-1).sum(1).tolist(),max_abs=diff.abs().amax(1).tolist(),
        relative_l2=(diff.norm(dim=1)/ctx.flatten(1).norm(dim=1)).tolist(),
        bf16_differences=(ctx.bfloat16()!=old.bfloat16()).flatten(1).sum(1).tolist())
    print(summary)
    (OUT/'encode.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run()
