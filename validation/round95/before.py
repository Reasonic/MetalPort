from pathlib import Path
import json
import metalport.sharding as sh

root=Path(__file__).resolve().parents[2]
assert Path(sh.__file__).resolve().parent==root/'.cache/round95/before/metalport'
assert not hasattr(sh.GatedMLPShard,'load_many')
(root/'outputs/round95/before.json').write_text(json.dumps(dict(batch=False)))
