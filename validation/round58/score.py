import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round58'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round57/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round58/before')
    assert re.search(r'Ran 269 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=269,before=read(OUT/'before.json'))
    assert report['before']['rejected']==2
    for mode in ('source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['mode']==mode and r['device']=='mps' and r['fallback']=='0'
        assert r['calls']['cuda_subset/grid_stride']==r['calls']['cuda_subset/metal']==70
        assert len({(x['kernel'],x['n']) for x in r['rows']})==10
        assert all(x['exact'] and all(len(v)==6 for v in x['warm_ms']) for x in r['rows'])
        report[mode]=r
    for mode in ('mpsify','TorchDevice'):
        row=read(OUT/(mode+'.json'))
        assert row['missing']=='cupy'
        row['revision']=read(ROOT/'evidence/round15/competitors.json')['competitors'][mode]
        report[mode]=row
    (ROOT/'evidence/round58/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
