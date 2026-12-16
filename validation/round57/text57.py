"""Explicit CPU stage, isolated from both MPS placement modes."""
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
import torch
from diffusers import LTXPipeline
from transformers import T5EncoderModel,T5TokenizerFast
from safetensors.torch import save_file

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round57'
PROMPTS=['Cinematic wide shot of a bright red sailboat moving slowly across a sunlit mountain lake. A white sail billows in the wind. Gentle ripples spread across the blue water. The camera remains still.',
         'blur, text, watermark, oversaturation, flicker, distortion']


@torch.inference_mode()
def run(base):
    start=perf_counter()
    tokenizer=T5TokenizerFast.from_pretrained(base/'tokenizer',local_files_only=True)
    text=T5EncoderModel.from_pretrained(base/'text_encoder',local_files_only=True,
                                       dtype=torch.float32,use_safetensors=True,low_cpu_mem_usage=True).eval()
    assert all(t.device.type=='cpu' for t in text.parameters())
    pipe=LTXPipeline(None,None,text,tokenizer,None)
    load=perf_counter()-start
    t=perf_counter()
    x,mask=pipe._get_t5_prompt_embeds(PROMPTS,device=torch.device('cpu'))
    seconds=perf_counter()-t
    assert x.shape==(2,128,4096) and mask.shape==(2,128) and x.isfinite().all()
    dst=OUT/'context.safetensors'
    save_file({'context':x.contiguous(),'mask':mask.contiguous()},str(dst))
    row=dict(sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),load_s=load,encode_s=seconds,
             device='cpu',prompts=PROMPTS,shape=list(x.shape))
    (OUT/'text.json').write_text(json.dumps(row,indent=2)+'\n')
    print('T5 complete',load,seconds,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
