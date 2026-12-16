from pathlib import Path
import hashlib
import json
import re

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round36'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round35/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round36/before')
    assert re.search(r'Ran 220 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=220)
    for mode in ('before','source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['device']=='mps' and r['fallback']=='0'
        if mode=='before':
            assert all(isinstance(r[k],str) for k in ('paged','rotary','sparse'))
        else:
            assert all(r['calls'][k]==8 for k in ('flash_attn_kvcache/paged','flash_attn_kvcache/rotary_fp32','attention/block_sparse'))
            for key in ('sparse','paged'):
                t=r[key]
                assert max(t['max_abs'])<2e-5 and min(t['sampled_live_bytes'])>0 and all(len(a)==6 for a in t['ms'])
        report[mode]=r
    (ROOT/'evidence/round36/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
