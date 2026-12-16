import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round39'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round38/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round39/before')
    assert re.search(r'Ran 226 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=226,before=read(OUT/'before.json'))
    assert '_scaled_mm' in report['before']['error']
    for mode in ('source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['device']=='mps' and r['fallback']=='0' and len(r['rows'])==12
        assert r['calls']['fp8.scaled_mm/emulated']==72 and r['calls']['fp8.gemm/block_fp32']==36
        assert all(t['max_abs_vs_cpu_quantized']<1e-5 and len(t['ms'][1])==8 for t in r['rows'])
        report[mode]=r
    (ROOT/'evidence/round39/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
