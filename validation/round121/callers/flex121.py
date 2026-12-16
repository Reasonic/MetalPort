import torch
from torch.nn.attention.flex_attention import flex_attention


def penalty(score, b, h, q, k):
    delta = abs(q - k)
    capped = 3.5 * torch.tanh(score / 3.5)
    return torch.where((h % 2 == 0) | (q >= k), capped - delta * 0.013, -float('inf'))


def run(q,k,v):
    return flex_attention(q,k,v,score_mod=penalty,enable_gqa=True)
