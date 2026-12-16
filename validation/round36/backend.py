from flash_attn import flash_attn_with_kvcache,flash_attn_varlen_func


def place(t):
    return t.cuda()
