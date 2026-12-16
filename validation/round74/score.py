import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round74'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round73/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round74/before')
    assert re.search(r'Ran 315 tests .*\n\nOK\n',(ROOT/'outputs/round72/tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=315)
    from statistics import median
    assert report['runtime']==prev['runtime']
    report['suite_reused']='round72'
    ref=prev['unsloth']
    for mode in ('native','source','dynamic','auto','defaults','precision'):
        r=read(OUT/(mode+'.json'))
        assert r['mode']==mode and r['platform']=='vllm_metal.platform'
        assert r['weight']==ref['weight'] and len(r['tokens'])==8
        assert r['versions']['vllm']=='0.35.0+cpu' and r['versions']['vllm-metal']=='0.35.0'
        assert len(r['warm_ms'])==6 and median(r['warm_ms'])==r['median_ms']
        assert min(r['warm_ms'])>0 and min(r['first_ms'],r['import_s'],r['setup_s'])>0
        matched=mode not in ('auto','defaults')
        assert (r['tokens']==ref['tokens'])==r['match']==matched
        assert r['configured_dtype']==('torch.float32' if matched else 'torch.bfloat16')
        assert set(r['calls']) <= {'torch.device'}
        report[mode]=r
    assert report['auto']['tokens']==report['defaults']['tokens']
    (ROOT/'evidence/round74/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
