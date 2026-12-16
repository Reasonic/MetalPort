from diffusers.quantizers.gguf.utils import dequantize_gguf_tensor


def unpack(w):
    return dequantize_gguf_tensor(w)


def place(t):
    return t.cuda()
