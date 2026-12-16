import json
from pathlib import Path
import os
import sys
import torch

ROOT=Path(__file__).resolve().parents[2]
PROJECT=ROOT/'.cache/splat/splatter-image-78a6ad098e0cdc40c59c8ec98ca4fa439870fabd'
sys.path.insert(0,str(PROJECT))
mode=sys.argv[1]
assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
if mode=='before':
    import metalport
    assert Path(metalport.__file__).resolve().parent==ROOT/'.cache/round42/before/metalport'
    active=metalport.enable('mps',root=PROJECT,placement='source')
else:
    sys.path.insert(0,str(ROOT/'validation/round41'))
    from segment import competitor
    competitor(mode)
try:
    from gaussian_renderer import render_predicted
except ModuleNotFoundError as exc:
    assert exc.name=='diff_gaussian_rasterization'
    print(mode,exc.name)
    (ROOT/'outputs/round42'/(mode+'.json')).write_text(json.dumps(dict(missing=exc.name)))
else:
    raise AssertionError()
