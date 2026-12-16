"""Audit measured softmax cases, prior Triton examples and the exact tested runtime."""
from pathlib import Path
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/round24'


def read(path):
    return json.loads(path.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    old = read(ROOT/'evidence/round23/results.json')
    assert runtime(ROOT/'.cache/round24/before')==old['runtime']
    assert re.search(r'Ran 182 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    result = dict(runtime=runtime(ROOT),host=old['host'],tests=182,before=read(OUT/'before.json'),regressions={})
    for mode in ('source','dynamic'):
        r = read(OUT/f'{mode}.json')
        assert r['device']=='mps' and r['fallback']=='0' and sum(r['calls'].values())==126
        assert len(r['rows'])==18 and all(t['max_abs_vs_mps']<2e-6 for t in r['rows'])
        result[mode]=r
        matrix = json.loads((OUT/f'matrix-{mode}.log').read_text().splitlines()[-1])
        assert len(matrix['rows'])==8 and all(t['exact_vs_mps'] for t in matrix['rows'])
        result['regressions'][mode+'/matrix']=matrix
        for key in ('add_kernel','_fg_kernel','_exact_forward_kernel','softmax','gemm'):
            rnd = 20 if 'kernel' in key else 21
            row = read(ROOT/f'outputs/round{rnd}/coverage24'/key/mode/'status.json')
            ref = old['regressions'][f'{mode}/{key}']
            assert row['device']=='mps' and row['exit']==0 and row['calls']==ref['calls']
            if rnd==20:
                assert row['trials']==ref['trials']
            else:
                assert row['fallback']=='0' and len(row['trials'])==len(ref['trials'])
                for a,b in zip(row['trials'], ref['trials']):
                    assert a['max_abs']<=max(b['max_abs'],1e-5)
            result['regressions'][f'{mode}/{key}']=row
    (ROOT/'evidence/round24/results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('36 placement and input cases, 26 regression cases verified')


if __name__=='__main__':
    main()
