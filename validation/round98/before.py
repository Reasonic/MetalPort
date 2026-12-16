import inspect,json
from pathlib import Path
import metalport
from metalport.sharding import GatedMLPShard
root=Path(__file__).resolve().parents[2]
assert Path(metalport.__file__).resolve().parent==root/'.cache/round98/before/metalport'
assert 'scale_layers' not in inspect.signature(GatedMLPShard.load_many).parameters
(root/'outputs/round98/before.json').write_text(json.dumps(dict(batch_fp8=False)))
