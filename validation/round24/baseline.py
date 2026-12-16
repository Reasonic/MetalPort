from pathlib import Path
import json
import fixtures
from metalport.compat import prepare

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT/'.cache/round24/programs'
DIR.mkdir(exist_ok=True,parents=True)
for name in ('multi','causal','dense','single'):
    (DIR/f'{name}.py').write_text(getattr(fixtures,name.upper()))
if __name__=='__main__':
    p = prepare(DIR)
    assert len({x['file'] for x in p['findings'] if x['kind']=='review'})==4
    print([x['action'] for x in p['findings'] if 'normalize:' in x['action']])
    (ROOT/'outputs/round24/before.json').write_text(json.dumps(p,indent=2)+'\n')
