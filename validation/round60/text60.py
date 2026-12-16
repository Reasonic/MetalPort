"""Run the original Qwen3 text stage once on CPU before image trials."""
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
import torch
from diffusers import Flux2KleinPipeline
from transformers import Qwen3ForCausalLM,Qwen2TokenizerFast
from safetensors.torch import save_file

OUT=Path(__file__).resolve().parents[2]/'outputs/round60'
PROMPT='A detailed editorial photograph of a small red sailboat with a tall white sail on a deep blue alpine lake at sunrise, pine trees on a rocky shore, calm reflections and soft warm light. No text.'


@torch.inference_mode()
def run(base):
    start=perf_counter()
    tokenizer=Qwen2TokenizerFast.from_pretrained(base/'tokenizer',local_files_only=True)
    model=Qwen3ForCausalLM.from_pretrained(base/'text_encoder',local_files_only=True,
                                          dtype=torch.bfloat16,use_safetensors=True,low_cpu_mem_usage=True).eval()
    assert all(t.device.type=='cpu' for t in model.parameters())
    load=perf_counter()-start
    t=perf_counter()
    x=Flux2KleinPipeline._get_qwen3_prompt_embeds(model,tokenizer,PROMPT,device=torch.device('cpu'))
    seconds=perf_counter()-t
    assert x.shape[:2]==(1,512) and x.isfinite().all()
    dest=OUT/'context.safetensors'
    save_file({'context':x.contiguous()},str(dest))
    row=dict(sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),load_s=load,encode_s=seconds,
             device='cpu',prompt=PROMPT,shape=list(x.shape),dtype=str(x.dtype))
    (OUT/'text.json').write_text(json.dumps(row,indent=2)+'\n')
    print('Qwen3 complete',load,seconds,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
