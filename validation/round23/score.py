"""Audit measured matrix cases, prior Triton examples and the exact tested runtime."""
from pathlib import Path
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/round23'


def read(path):
    return json.loads(path.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    old = read(ROOT/'evidence/round22/results.json')
    assert runtime(ROOT/'.cache/round23/before')==old['runtime']
    assert re.search(r'Ran 178 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    result = dict(runtime=runtime(ROOT),host=old['host'],tests=178,before=read(OUT/'before.json'),regressions={})
    for mode in ('source','dynamic'):
        r = read(OUT/f'{mode}.json')
        assert r['device']=='mps' and r['fallback']=='0' and r['calls']['triton.matrix/fp32']==72
        assert len(r['rows'])==8 and all(t['exact_vs_mps'] and t['relative_l2'] < .005 for t in r['rows'])
        result[mode]=r
        for key in ('add_kernel','_fg_kernel','_exact_forward_kernel','softmax','gemm'):
            rnd = 20 if 'kernel' in key else 21
            row = read(ROOT/f'outputs/round{rnd}/coverage23'/key/mode/'status.json')
            ref = old['regressions'][f'{mode}/{key}']
            assert row['device']=='mps' and row['exit']==0 and row['calls']==ref['calls']
            if rnd==20:
                assert row['trials']==ref['trials']
            else:
                assert row['fallback']=='0' and len(row['trials'])==len(ref['trials'])
                for a,b in zip(row['trials'], ref['trials']):
                    assert a['max_abs']<=max(b['max_abs'],1e-5)
            result['regressions'][f'{mode}/{key}']=row
    (ROOT/'evidence/round23/results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('16 placement and input cases, 10 regression cases verified')


if __name__=='__main__':
    main()
