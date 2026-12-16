from pathlib import Path
from metalport import sharding

root=Path(__file__).resolve().parents[2]
assert Path(sharding.__file__).resolve().parent==root/'.cache/round100/before/metalport'
assert not hasattr(sharding,'RoutedMLPGroup')
(root/'outputs/round100/before.json').write_text('{"worker_routing": false}\n')
