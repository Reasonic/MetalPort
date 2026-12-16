import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round37'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round36/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round37/before')
    assert re.search(r'Ran 222 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=222,before=read(OUT/'before.json'))
    assert report['before']['review']
    for mode in ('source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['device']=='mps' and r['fallback']=='0' and r['sparse_max_abs']<1e-5
        assert r['calls']['scatter/grouped']==9 and r['calls']['sparse_conv3d/metal']==1
        for k in ('sum','contention','mean'):
            assert all(t['relative_l2']<1e-4 for t in r[k]) and r[k][-1]['identical']
        report[mode]=r
    (ROOT/'evidence/round37/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
