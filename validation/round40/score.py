import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round40'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round39/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round40/before')
    assert re.search(r'Ran 228 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=228,before=read(OUT/'before.json'))
    assert report['before']['inference']
    for mode in ('source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['device']=='mps' and r['fallback']=='0' and r['calls']['training/grid_adjoint_metal']==192
        for key in ('fp32','bf16'):
            item=r[key]['mps']
            assert item['resume_exact'] and item['losses'][-1]<item['losses'][0]*.01
            assert max(item['gradients'])<1e-5 and max(item['state'])<.001
        report[mode]=r
    (ROOT/'evidence/round40/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
