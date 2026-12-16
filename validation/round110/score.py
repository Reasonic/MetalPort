import json
from pathlib import Path
from statistics import median
from validation.round98.score import runtime

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round110'
BASE=ROOT/'.cache/round110'
previous=json.loads((ROOT/'evidence/round109/results.json').read_bytes())
assert previous['runtime']==runtime(BASE/'before')
current=runtime(ROOT)
assert current==runtime(BASE/'unpacked')
assert {k for k,v in current.items() if previous['runtime'].get(k)!=v}=={'vector.py','row_fusion.py'}
for prefix in ('','wheel-'):
    log=(OUT/f'{prefix}tests.log').read_text()
    assert 'Ran 437 tests' in log and '\nOK\n' in log


def read(name):
    return json.loads((OUT/f'{name}.json').read_bytes())


results={}
ratios={}
for mode in ('source','dynamic'):
    exact=results['exact-'+mode]=read('exact-'+mode)
    assert exact['mode']==mode and exact['cases']==36 and exact['exact']
    assert exact['sha256']==previous['results']['before']['sha256']
    for name in ('operator','classifier'):
        model=name=='classifier'
        for variant in ('before','after'):
            key=f'{name}-{mode}-{variant}'
            data=results[key]=read(key)
            assert (data['device'],data['mode'],data['fallback'])==('mps',mode,'0')
            assert data['setup_s']>0 and data['sha256']==exact['sha256']
            calls=data['calls']
            count=14 if model else 180
            assert calls['triton.rows/loop']==count
            if variant=='before':
                assert calls['triton.rows/torch']==count
            else:
                assert calls['triton.rows/math_metal']==(14 if model else 90)
                assert calls.get('triton.rows/pitched_metal',0)==(0 if model else 90)
            rows=data['rows']
            ref=previous['results'][('classify-' if model else '')+mode]
            if model:
                assert data['top5']==ref['top5'] and data['forward_s']>0
            assert len(rows)==len(ref['rows'])
            for r,t in zip(rows,ref['rows']):
                assert all(r[k]==v for k,v in t.items() if k not in ('first','warm','median'))
                assert r['median']==list(map(median,r['warm'])) and min(r['first'])>0
                assert all(len(v)==(6 if model else 4) and min(v)>0 for v in r['warm'])
    before,after=[results[f'operator-{mode}-{s}']['rows'] for s in ('before','after')]
    paired=[a['median'][1]/b['median'][1] for a,b in zip(before,after)]
    ratios[mode]=dict(median=median(paired),wins=sum(x>1 for x in paired))
    for pre in ('native-','native-wheel-'):
        name=pre+mode
        n=results[name]=read(name)
        assert n['version']=='2.14.0' and n['mode']==mode and n['fallback']=='0'
        assert n['exact'] and n['copies']==10 and 0<n['both']<=n['pending']<=6
        assert n['calls']['stream/native_wait']==22 and min(n['timing'])>0
        start,held,cache,empty,reset=n['memory']
        assert held[0]>start[0] and held[1]==cache[1]>empty[1] and cache[0]==start[0]
        assert empty[2:]==held[2:] and reset[:2]==reset[2:]
report=dict(runtime=current,host=json.loads((ROOT/'evidence/round108/results.json').read_bytes())['host'],
            tests=437,wheel_tests=437,ratios=ratios,results=results)
(ROOT/'evidence/round110/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(ratios)
