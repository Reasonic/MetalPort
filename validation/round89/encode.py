"""Upstream CPU prompt encoding using verified weights and local tokenizers."""
import hashlib
import json
import os
from time import perf_counter
import torch
from safetensors.torch import save_file
from diffusers import HunyuanVideo15Pipeline,AutoencoderKLHunyuanVideo15
from diffusers.pipelines.hunyuan_video1_5.pipeline_hunyuan_video1_5 import format_text_input
from transformers import Qwen2TokenizerFast,ByT5Tokenizer,Qwen2_5_VLTextModel,T5EncoderModel
from fetch import DEST,OUT

PROMPT=('A cinematic close-up of a bright orange goldfish slowly swimming from left to right '
        'through clear turquoise water. Its long translucent orange fins ripple gently. '
        'Tiny bubbles drift upwards. Soft sunlight filters through the water above. '
        'A single goldfish fills the frame, vivid orange against a deep teal background. '
        'Steady underwater camera, natural motion, realistic photography.')
NEGATIVE='blurry, low quality, distorted, static, text, logo, subtitles, watermark, flicker, artifacts'


def construct():
    with torch.device('meta'):
        vae=AutoencoderKLHunyuanVideo15.from_config(AutoencoderKLHunyuanVideo15.load_config(DEST/'vae'))
    tok=Qwen2TokenizerFast.from_pretrained(DEST/'tokenizer',local_files_only=True)
    tok2=ByT5Tokenizer.from_pretrained(DEST/'tokenizer_2',local_files_only=True)
    pipe=HunyuanVideo15Pipeline(None,tok,None,vae,None,None,tok2,None)
    prompts=[PROMPT,NEGATIVE]
    lengths=[len(tok.apply_chat_template(format_text_input([p],pipe.system_message),add_generation_prompt=True,
                                          tokenize=True,return_dict=True)['input_ids'][0]) for p in prompts]
    assert tok.padding_side=='right' and max(lengths)<108+128, (tok.padding_side,lengths)
    pipe.tokenizer_max_length=128
    return pipe,prompts,lengths


@torch.inference_mode()
def run():
    torch.set_num_threads(6)
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    start=perf_counter()
    pipe,prompts,lengths=construct()
    assert len(json.loads((OUT/'text-files.json').read_bytes()))==4
    encoder,info=Qwen2_5_VLTextModel.from_pretrained(DEST/'text_encoder',dtype=torch.bfloat16,
                  local_files_only=True,use_safetensors=True,output_loading_info=True)
    assert not any(info.values()),info
    pipe.text_encoder=encoder.eval()
    second,info=T5EncoderModel.from_pretrained(DEST/'text_encoder_2',dtype=torch.float32,
                  local_files_only=True,use_safetensors=True,output_loading_info=True)
    assert not any(info.values()),info
    pipe.text_encoder_2=second.eval()
    setup=perf_counter()-start
    print('setup',setup,flush=True)
    start=perf_counter()
    vals=pipe.encode_prompt(prompt=prompts,batch_size=2,num_videos_per_prompt=1,
                            device=torch.device('cpu'),dtype=torch.float16)
    elapsed=perf_counter()-start
    names=['prompt_embeds','prompt_embeds_mask','prompt_embeds_2','prompt_embeds_mask_2']
    data={}
    for j,prefix in enumerate(('','negative_')):
        for name,x in zip(names,vals):
            t=x[j:j+1].contiguous().clone()
            assert torch.isfinite(t).all() and t.device.type=='cpu'
            data[prefix+name]=t
        assert data[prefix+'prompt_embeds_mask'].sum()==lengths[j]-108
        assert not data[prefix+'prompt_embeds_mask_2'].any() and not data[prefix+'prompt_embeds_2'].any()
    assert not torch.equal(vals[0][0],vals[0][1])
    path=OUT/'prompts.safetensors'
    save_file(data,path)
    metrics=dict(prompts=prompts,lengths=lengths,shapes=[list(v.shape) for v in vals],device='cpu',
                 setup_s=setup,encode_s=elapsed,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(metrics,flush=True)
    (OUT/'encode.json').write_text(json.dumps(metrics,indent=2)+'\n')


if __name__=='__main__':
    run()
