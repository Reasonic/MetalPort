import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round93'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round92/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round93/before')
    assert re.search(r'Ran 363 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=363,before=read(OUT/'before.json'))
    from statistics import median
    assert re.search(r'Ran 363 tests .*\n\nOK\n',(OUT/'wheel-tests.log').read_text())
    assert runtime(ROOT/'.cache/round93/unpacked')==report['runtime']
    report['wheel_tests']=363
    assert {k for k,v in report['runtime'].items() if prev['runtime'].get(k)!=v}=={'infer_attention.py','infer_attention.metal','audit.py'}
    assert set(prev['runtime'])<=set(report['runtime']) and report['before']['review']==4
    ids=[]
    for mode in ('source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['mode']==mode and r['device']=='mps' and r['fallback']=='0'
        assert r['calls']=={'flashinfer/grouped_fp32':282,'flashinfer/decode':42,'flashinfer/lse':282,
                            'flashinfer/prefill':240,'flashinfer/cascade':72,'flashinfer/metal_pair':48,
                            'flashinfer/cascade_in_place':24}
        assert len(r['rows'])==len({(tuple(x['shape']),x['layout'],x['dtype']) for x in r['rows']})==30
        for x in r['rows']:
            assert len(x['ms'])==6 and x['median_ms']==median(x['ms']) and min(x['ms'])>0
            assert x['lse_max']<1e-4 and x['relative_l2']<{'torch.float32':2e-5,'torch.float16':.003,'torch.bfloat16':.02}[x['dtype']]
        report[mode]=r
        print(mode,max(x['lse_max'] for x in r['rows']),max(x['relative_l2'] for x in r['rows']))
        for base in (True,False):
            q=read((OUT/'base' if base else OUT)/('qwen-'+mode+'.json'))
            assert q['mode']==mode and q['device']=='mps' and q['fallback']=='0'
            assert q['calls']['flashinfer/cascade']==840 and q['calls']['flashinfer/lse']==1800
            assert q['calls'].get('flashinfer/metal_pair',0)==(0 if base else 840)
            assert len(q['generated'])==8 and q['relative_l2']<1e-4
            assert q['sha256']==read(ROOT/'evidence/round22/results.json')['attention']['flash-qwen-source']['sha256']['model.safetensors']
            ids.append(q['generated'])
            for key in ('probe93','sdpa'):
                assert len(q['warm_ms'][key])==4 and q['median_ms'][key]==median(q['warm_ms'][key])
            report[('grouped-' if base else 'fused-')+mode]=q
    assert all(v==ids[0] for v in ids)
    for mode in ('mpsify','TorchDevice'):
        r=read(OUT/(mode+'.json'))
        assert r==dict(missing='flashinfer')
        report[mode]=r
    (ROOT/'evidence/round93/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
