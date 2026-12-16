"""Repeat optional xFormers runs without overwriting prior measurements."""
from pathlib import Path
import importlib.util
import json

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('transfer20',ROOT/'validation/round20/run.py')
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)
suite.verify()
suite.OUT = ROOT/'outputs/round22'
rows = {}
for key in ('depth','dino'):
    for mode in ('source','dynamic'):
        suite.launch(key,mode,'width')
        path = Path('width')/key/mode/'status.json'
        row = json.loads((suite.OUT/path).read_bytes())
        prev = json.loads((ROOT/'outputs/round20'/path).read_bytes())
        assert row['exit']==0 and row['device']=='mps' and row['calls']==prev['calls']
        assert any('memory_efficient_attention' in name and n==12 for name,n in row['calls'].items())
        assert row['output_sha256']==prev['output_sha256'] and row['input_sha256']==prev['input_sha256']
        rows[key+'/'+mode]=row
(suite.OUT/'optional.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
