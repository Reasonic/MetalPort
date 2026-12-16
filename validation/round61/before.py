from prepare import BASE, OUT, FILE, names, PARTS
from pathlib import Path
import json
import metalport
from metalport.sharding import _read
from metalport.runtime import Unsupported

assert Path(metalport.__file__).resolve().parent==BASE/'before/metalport'
errors=[]
for key in PARTS:
    try:
        _read(FILE,names(key),0,2,'cpu')
    except Unsupported as e:
        errors.append(str(e))
assert len(errors)==2
(OUT/'before.json').write_text(json.dumps(dict(rejected=errors),indent=2)+'\n')
