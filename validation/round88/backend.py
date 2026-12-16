from diffusers.quantizers.gguf.utils import dequantize_gguf_tensor


def unpack(w):
    return dequantize_gguf_tensor(w)


def forward(model,inputs):
    return model(**{key:value.cuda() for key,value in inputs.items()},return_dict=False)[0]
