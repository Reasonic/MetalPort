from pathlib import Path
import importlib.util
import json
import metalport

ROOT=Path(__file__).resolve().parents[2]
assert Path(metalport.__file__).resolve().parent==ROOT/'.cache/round59/before/metalport'
assert importlib.util.find_spec('metalport.sharding') is None
(ROOT/'outputs/round59/before.json').write_text(json.dumps(dict(sharding=False)))
