"""Reuse the small guided configuration, changing only the denoiser dtype."""
from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(1,str(ROOT/'validation/round51'))
from video import run

if __name__=='__main__':
    run(sys.argv[1],'clip',target=ROOT/'outputs/round55',precision=torch.bfloat16 if sys.argv[1]=='native' else torch.float16)
