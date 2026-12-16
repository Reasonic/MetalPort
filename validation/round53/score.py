import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round53'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round52/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round53/before')
    assert re.search(r'Ran 264 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=264,before=read(OUT/'before.json'))
    assert 'Unrecognized' in report['before']['rejected']
    for mode in ('source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['device']=='mps' and r['fallback']=='0' and r['mode']==mode
        assert len(r['rows'])==6 and r['calls']['cpp_extension/generated']==6*9*3
        assert [row['n'] for row in r['rows']]==[1,255,256,257,65539,1048576]
        assert all(row['exact'] and all(len(x)==8 for x in row['warm_ms']) for row in r['rows'])
        report[mode]=r
    for mode in ('mpsify','TorchDevice'):
        row=read(OUT/(mode+'.json'))
        assert row['original_loader'] and not row['cuda_home']
        row['revision']=read(ROOT/'evidence/round15/competitors.json')['competitors'][mode]
        report[mode]=row
    (ROOT/'evidence/round53/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
