"""Recheck heterogeneous, shared and windowed pages with the updated planner."""
import json
from pathlib import Path
import sys
if __name__=='__main__' and sys.argv[1] in ('mpsify','TorchDevice'):
    from validation.round41.segment import competitor
    competitor(sys.argv[1])
from validation.round104.measure import run

if __name__=='__main__':
    mode=sys.argv[1]
    folder=Path(__file__).resolve().parents[2]/'outputs/round116'
    (folder/f'{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
