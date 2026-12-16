import json
import re
from pathlib import Path
from statistics import median
from validation.round98.score import runtime

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round99'
prior=json.loads((ROOT/'evidence/round98/results.json').read_bytes())
assert prior['runtime']==runtime(ROOT/'.cache/round99/before')
current=runtime(ROOT)
assert current==runtime(ROOT/'.cache/round99/unpacked')
assert {k for k,v in current.items() if prior['runtime'].get(k)!=v}=={
    'aten_binding.py','compat.py','placement.py','vector_plan.py','vector.py','row_fusion.py',
    'cuda_subset.py','cupy_ops.py','cupy_plan.py','infer_attention.py','infer_attention.metal'}
for prefix in ('','wheel-'):
    assert re.search(r'Ran 387 tests .*\n\nOK\n',(OUT/(prefix+'tests.log')).read_text())
results={p.stem:json.loads(p.read_bytes()) for p in OUT.glob('*.json')}
assert results['before']['review'] and results['unary-before']['review']
assert results['bias-before']['rejected'] and results['paired-before']['rejected']
for name in ('mpsify','TorchDevice'):
    assert results[name]['missing']=='triton' and results['unary-'+name]['missing']=='cupy'
ratios={}
for mode in ('source','dynamic'):
    for prefix,n in [('',18),('paired-',14),('unary-',16),('bias-',26),('bias-isolated-',26)]:
        key=prefix+mode
        r=results[key]
        assert (r['mode'],r['device'],r['fallback'])==('isolated-'+mode if 'isolated' in key else mode,'mps','0')
        rows=r['rows']
        assert len(rows)==n
        c=r['calls']
        if not prefix:
            assert c['triton.rows/pitched_metal']==72 and c['triton.rows/math_metal']==144
            assert r['rejected']==4
        elif prefix=='paired-':
            assert c['aten/module']==1 and c['aten/checked']==c['cuda_subset/metal']==252 and r['rejected']==9
        elif prefix=='unary-':
            assert c['cupy/compile_metal']==1 and c['cuda_subset/metal']==96
            assert {v['tag'] for v in rows}=={'wan','hunyuan','synthetic'}
        else:
            assert c['flashinfer/capped_bias_metal']==112 and c['flashinfer/alibi']==104
        for v in rows:
            assert v['median']==list(map(median,v['warm'])) and all(min(t)>0 for t in v['warm'])
            if not prefix:
                bound={'torch.float32':2e-6,'torch.float16':.001,'torch.bfloat16':.008}[v['dtype']]
                assert max(max(x) for x in v['l2'])<bound
            elif prefix=='paired-':
                assert v['exact']
            elif prefix=='unary-':
                assert v['maximum']<3e-6
            else:
                assert v['l2']<.005
                if 'isolated' in key:
                    assert min(v['peak'])>0
        ratios[key]=median(v['median'][0]/v['median'][1] for v in rows)
report=dict(host=prior['host'],runtime=current,ratios=ratios,tests=387,wheel_tests=387,results=results)
(ROOT/'evidence/round99/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(ratios)
