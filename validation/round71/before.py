from pathlib import Path
import json
import metalport
from metalport.compat import prepare
from metalport.cuda_binding import resolve
from metalport.runtime import Unsupported
from fixtures import TRITON,DECL,PLANE,SINGLE,VOLUME

root=Path(__file__).resolve().parents[2]
assert Path(metalport.__file__).resolve().parent==root/'.cache/round71/before/metalport'
file=root/'.cache/round71/src/iterate.py'
file.write_text(TRITON)
review=prepare(file)['review_count']
assert review>0
rejected=[]
for cpp,cu,name in [(DECL,PLANE,'combine'),(SINGLE,VOLUME,'transform')]:
    try:
        resolve(cpp,cu,[name],{})
    except Unsupported:
        rejected.append(name)
assert len(rejected)==2
(root/'outputs/round71/before.json').write_text(json.dumps(dict(review=review,rejected=rejected))+'\n')
