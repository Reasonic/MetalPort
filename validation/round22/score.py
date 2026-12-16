"""Check local records before exporting numerical evidence without models or media."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/round22'
E = ROOT/'evidence/round22'
MODES = ('source','dynamic')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime(folder):
    return {p.name:sha(p) for p in sorted((folder/'metalport').iterdir())
            if p.suffix in ('.py','.cu','.metal')}


def regress():
    checks = read(E/'regression.json')
    assert len(checks)==44 and checks==read(ROOT/'evidence/round21/regression.json')
    results = {}
    for mode in MODES:
        for rnd, jobs in [(19,('tiny','tiny2','cuda','splat')),
                          (20,('spy','depth','dino','add_kernel','_fg_kernel','_exact_forward_kernel')),
                          (21,('style','fixed','softmax','gemm','quant'))]:
            folder = ROOT/'outputs'/f'round{rnd}'
            for key in jobs:
                group = Path(key)
                if rnd==19:
                    group /= 'inputs' if key.startswith('tiny') else 'RubberWhale'
                path = folder/'coverage22'/group/mode
                prev = folder/('current' if rnd==19 else 'final')/group/mode
                row = read(path/'status.json')
                old = read(prev/'status.json')
                assert row['device']=='mps' and row['exit']==0 and (row['calls'] or key=='dino' and row['layers']['MemEffAttention']==12)
                if rnd!=20:
                    assert row['fallback']=='0'
                saved = {k:row[k] for k in ('device','fallback','calls','shape','exit','layers') if k in row}
                if rnd==19:
                    a,b = [np.load(p/'result.npy',allow_pickle=False) for p in (path,prev)]
                    assert a.shape==b.shape and np.isfinite(a).all()
                    err = float(np.max(np.abs(a-b)))
                    assert err <= (1e-5 if key in ('cuda','splat') else 0)
                    saved['max_abs']=err
                elif rnd==20 and 'kernel' not in key:
                    assert row['output_sha256']==old['output_sha256']
                    saved['sha256']=row['output_sha256']
                elif key=='fixed':
                    assert row['sha256']==old['sha256']==sha(path/'result.npy')
                    saved['sha256']=row['sha256']
                elif key=='style':
                    assert row['sha256']==sha(path/'sample/000000.png')
                    saved['sample_sha256']=row['sha256']
                else:
                    assert row['trials']
                    if rnd==20:
                        assert row['trials']==old['trials']
                    saved['trials'] = row['trials']
                results[f'{mode}/{key}']=saved
    return results


def main():
    prior = read(ROOT/'evidence/round21/results.json')
    assert runtime(ROOT/'.cache/round22/before')==prior['runtime']
    log = (OUT/'tests.log').read_text()
    assert re.search(r'Ran 174 tests .*\n\nOK\n',log)
    attention,operators,scans = {},{},{}
    for mode in MODES:
        for name in ('qwen','minilm'):
            for backend in ('flash','xops'):
                key = f'{backend}-{name}-{mode}'
                record = read(OUT/(key+'.json'))
                assert record['fallback']=='0' and record['device']=='mps' and record['placement']==mode
                assert len(record['rows'])==3 and all(r['max_abs']==0 and r['calls'] for r in record['rows'])
                attention[key]=record
        operators[mode]=read(OUT/f'ops-{mode}.json')
        scans[mode]=read(OUT/f'scans-{mode}.json')
        assert len(operators[mode]['trials'])==30 and len(scans[mode]['trials'])==12
        assert operators[mode]['device']==scans[mode]['device']=='mps'
    operators['cpu']=read(OUT/'ops-cpu.json')
    operators['before']=read(OUT/'ops-before.json')
    data = dict(host=prior['host'],tests=174,before=prior['runtime'],runtime=runtime(ROOT),
                optional=read(OUT/'optional.json'),attention=attention,operators=operators,scans=scans,regressions=regress())
    (E/'results.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print('Verified 24 attention comparisons, 60 operator cases, 24 scan cases and prior fixtures.')


if __name__=='__main__':
    main()
