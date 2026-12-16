from diffusers.quantizers.gguf.utils import dequantize_gguf_tensor


def materialize(weight):
    return dequantize_gguf_tensor(weight)


def forward(model,video,text,time,mask,rotary):
    return model(video.cuda(),text.cuda(),time.cuda(),attention_mask=mask.cuda(),
                 freqs_cis=(rotary[0].cuda(),rotary[1].cuda()))
