"""Reconstruct the isolated gather and contracted shader controls from the tested tree."""
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT/'.cache/round25'


def build(name):
    dest = CACHE/name/'metalport'
    dest.mkdir(exist_ok=False,parents=True)
    for p in (ROOT/'metalport').iterdir():
        if p.suffix in ('.py','.metal','.cu') and not (name=='gather' and p.name=='corr_sample.metal'):
            shutil.copyfile(p,dest/p.name)
    if name=='gather':
        path=dest/'corr_sample.py'
        s=path.read_text()
        s=s[:s.index('from functools')]+'''import torch

'''+s[s.index('from .runtime'):]
        s=s[:s.index('@lru_cache')]+s[s.index('def forward'):]
        s=s[:s.index('    impl =')]+'''    result = dispatch("corr_sample1d",Adapter("torch",_sample),volume,coords,radius,
'''+s[s.index('                      output_shape='):]
    else:
        path=dest/'corr_sample.metal'
        s=path.read_text()
        s=s[:s.index('        // Preserve')]+s[s.index('        out['):]
        s=s.replace('a + b :','left * (1.0f - fraction) + right * fraction :')
    path.write_text(s)


if __name__=='__main__':
    for name in ('gather','contracted'):
        build(name)
