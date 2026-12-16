import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round73'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round72/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round73/before')
    assert re.search(r'Ran 315 tests .*\n\nOK\n',(ROOT/'outputs/round72/tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=315)
    from statistics import median
    assert report['runtime']==prev['runtime']
    report['suite_reused']='round72'
    ref=prev['generate-source']
    for mode in ('mlx','unsloth','source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['backend']==mode and r['device']=='mlx.gpu' and r['dtype']=='float32'
        assert r['weight']==ref['weights'] and r['tokens']==ref['tokens'] and r['arrays']==290
        assert r['module']=='mlx_lm.models.qwen2' and r['versions']['unsloth']=='2026.12.9'
        assert len(r['warm_ms'])==6 and median(r['warm_ms'])==r['median_ms']
        assert min(r['warm_ms'])>0 and min(r['first_ms'],r['load_s'],r['setup_s'])>0
        if mode in ('source','dynamic'):
            assert r['calls']=={}
        report[mode]=r
    (ROOT/'evidence/round73/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
