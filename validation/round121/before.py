"""Probe the exact pre-compiler runtime, provided on PYTHONPATH."""
import ast
import json
from pathlib import Path
from metalport.cuda_subset import lower
from metalport.cupy_plan import module_sources
from metalport.compat import transform
from metalport.cuda_binding import resolve
from metalport.runtime import Unsupported

here=Path(__file__).parent/'callers'
cases={'reduce':'energy','lookup':'lookup','mirror':'mirror','prefix':'prefix','volume':'rearrange','state':'state','histogram':'aggregate','dynamic':'neighbors'}
sources={name:(here/(stem+'.cu')).read_text() for stem,name in cases.items()}
checks={name:lower(code,name) is None for name,code in sources.items()}
checks['module']=module_sources(sources['lookup']+'\n'+sources['prefix']) is None
tree=ast.parse((here/'extension121.py').read_text())
cpp,cu=[ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.value,ast.Constant)][:2]
try:
    resolve(cpp,cu,['pipeline'],{})
except Unsupported:
    checks['extension']=True
for name in ('triton121','flex121','cupy121'):
    _,events=transform(here/(name+'.py'))
    checks[name]=not any(e['kind']=='adapter' for e in events)
print(checks)
Path('outputs/round121/before.json').write_text(json.dumps(checks))
