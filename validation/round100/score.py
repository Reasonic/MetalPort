import json
import re
from pathlib import Path
from statistics import median
from validation.round98.score import runtime

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round100'
prior=json.loads((ROOT/'evidence/round99/results.json').read_bytes())
assert prior['runtime']==runtime(ROOT/'.cache/round100/before')
current=runtime(ROOT)
assert current==runtime(ROOT/'.cache/round100/unpacked')
assert {k for k,v in current.items() if prior['runtime'].get(k)!=v}=={'sharding.py'}
for prefix in ('','wheel-'):
    assert re.search(r'Ran 391 tests .*\n\nOK\n',(OUT/(prefix+'tests.log')).read_text())
results={p.stem:json.loads(p.read_bytes()) for p in OUT.glob('*.json')}
assert results['before']=={'worker_routing':False}
base=json.loads((ROOT/'evidence/round52/results.json').read_bytes())['qwen-source']
for mode in ('source','dynamic'):
    for rank in (0,1):
        key=f'{mode}-{rank}'
        live=results[key]
        pipe=results['pipeline-'+key]
        for r in [live,pipe]:
            assert (r['rank'],r['mode'],r['device'],r['fallback'])==(rank,mode,'cpu' if rank else 'mps','0')
        assert live['calls']['sharding/routed']==live['calls']['sharding/gloo_all_reduce']==260
        assert live['calls']['sharding/block_fp8']==52
        assert pipe['calls']['sharding/pipeline_step']==32
        for case,count in [('v3',23),('r1',29)]:
            row=live[case]
            assert row['rejected']==4 and row['table_size']==count
            if not rank:
                assert len(row['slots'])==26 and len(set(k for k,n in row['slots']))==23
                assert row['cache_exact'] and row['routes_exact'] and row['repeat_exact']
                assert row['cpu_l2']<1e-4 and row['local_l2']<1e-4
                assert row['median_ms']==[median(row[k][1:]) for k in ('local_ms','split_ms')]
        st=pipe['stage']
        assert st['keys']==145 and st['cache']==len(base['prompt'])+7
        assert st['median_ms']==median(st['warm_ms'])
        if not rank:
            nat=pipe['native']
            assert nat['median_ms']==median(nat['warm_ms'])
            assert st['tokens']==nat['tokens']==base['generated']
            assert st['relative_l2']<1e-4 and st['allocated']<nat['allocated']
            print(mode,st['median_ms']/nat['median_ms'],1-st['allocated']/nat['allocated'])
    loss=results['disconnect-'+mode]
    assert loss['mode']==mode and loss['peer_disconnected'] and loss['poisoned'] and 0<loss['latency_s']<15
report=dict(runtime=current,host=prior['host'],tests=391,wheel_tests=391,sha256=base['sha256'],results=results)
(ROOT/'evidence/round100/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
