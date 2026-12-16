"""Reproduce the pre-fusion control in its own process."""
import sys
import torch
import qwen
from metalport import infer_attention


def pair(a, sa, b, sb):
    return infer_attention.merge_states(torch.stack((a,b),1),torch.stack((sa,sb),1))


if __name__=='__main__':
    infer_attention.merge_state=pair
    qwen.OUT=qwen.OUT/'base'
    qwen.OUT.mkdir(exist_ok=True)
    qwen.run(sys.argv[1])
