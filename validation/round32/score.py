from pathlib import Path
import hashlib
import re
import json

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round32'


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=json.loads((ROOT/'evidence/round31/results.json').read_bytes())
    assert prev['runtime']==runtime(ROOT/'.cache/round32/before')
    assert re.search(r'Ran 212 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=212)
    for mode in ('before','source','dynamic'):
        r=json.loads((OUT/(mode+'.json')).read_bytes())
        assert r['device']=='mps' and r['fallback']=='0'
        if mode=='before':
            assert len(r['rows'])==2 and all('false constexpr' in v['error'] for v in r['rows'])
        else:
            assert len(r['rows'])==30 and r['calls']['triton.pointwise/multi_output']==420
            assert all(v['equal'] and all(len(t)==6 for t in v['ms']) for v in r['rows'])
        report[mode]=r
    (ROOT/'evidence/round32/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
