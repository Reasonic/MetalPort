"""Repeat the round 114 comparisons with the current kernel."""
import json
from pathlib import Path
import sys

mode=sys.argv[1]
if mode in ('mpsify','TorchDevice'):
    from validation.round41.segment import competitor
    competitor(mode)
from validation.round114.measure import run

if __name__=='__main__':
    folder=Path(__file__).resolve().parents[2]/'outputs/round115'
    (folder/f'{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
