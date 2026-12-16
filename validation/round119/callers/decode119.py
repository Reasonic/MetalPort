from torch.nn.functional import scaled_dot_product_attention


def place(q,k,v,mask):
    return q.cuda().transpose(1,2),k.cuda(),v.cuda(),mask.cuda() if mask is not None else None


def decode(q,k,v,mask):
    return scaled_dot_product_attention(q,k,v,attn_mask=mask,enable_gqa=True)
