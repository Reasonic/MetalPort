from bitsandbytes.functional import QuantState, dequantize_4bit, int8_vectorwise_dequant


def place(x):
    return x.cuda()
