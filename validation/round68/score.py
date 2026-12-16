import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round68'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round67/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round68/before')
    assert re.search(r'Ran 298 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=298,before=read(OUT/'before.json'))
    from statistics import median
    assert re.search(r'Ran 298 tests .*\n\nOK\n',(OUT/'wheel-tests.log').read_text())
    assert runtime(ROOT/'.cache/round68/unpacked')==report['runtime']
    report['wheel_tests']=298
    assert report['before']['eager_requests']==['0.weight','1.weight']
    assert set(report['runtime'])-set(prev['runtime'])=={'experts.py'}
    assert all(report['runtime'][k]==v for k,v in prev['runtime'].items())
    manifest=read(ROOT/'validation/round68/ranges.json')
    for label,entry in manifest.items():
        data=(ROOT/'.cache/round68'/label).read_bytes()
        assert len(data)==entry['length'] and hashlib.sha256(data).hexdigest()==entry['sha256']
    del data
    report['r1_range_bytes']=sum(e['length'] for e in manifest.values())
    native=read(OUT/'native.json')
    assert native['fallback']=='0' and native['device']=='mps' and native['output_l2']<1e-4
    assert len(native['repeat_ms'])==9 and median(native['repeat_ms'])==native['median_ms']
    report['native_r1_moe']=native
    for mode in ('source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['device']=='mps' and r['fallback']=='0' and r['mode']==mode
        assert r['calls']['expert_cache/load']==54 and r['calls']['expert_cache/hit']==218
        assert r['calls']['fp8.scaled_weight/block']==r['calls']['e4m3.unpack/metal']==181
        for name in ('v3','r1','r1_moe'):
            pair=r[name]
            b,e=pair['bounded'],pair['host_eager']
            assert pair['identical'] and b['ids']==e['ids']
            assert b['missing_rejected'] and b['peak']==8 and b['expert_bytes']==8*176160768
            assert (b['hits'],b['misses'],b['evictions'])==(
                (72,8,0) if name=='r1_moe' else (73,23,15))
            assert len(b['reads'])==b['misses'] and set(b['reads'])=={i for row in b['ids'] for i in row}
            assert e['expert_bytes']==len(set(b['reads']))*176160768
            for t in (b,e):
                assert t['output_l2']<1e-4 and t['weight_l2']<1e-4
                assert t['repeat_identical'] and min(t['setup_ms'],t['cold_last_ms'])>0
                assert len(t['repeat_ms'])==9 and min(t['repeat_ms'])>0
                assert t['median_ms']==median(t['repeat_ms'])
                if name=='r1_moe':
                    assert t['ids']==native['ids']
                else:
                    assert t['prefix_unchanged'] and len(t['ids'])==3 and t['prefill_ms']>0
                    assert all(len(set(row))==8 for row in t['ids'])
                    assert len(set(b['reads']))==22 and b['live_delta_bytes']<e['live_delta_bytes']
            if mode=='dynamic':
                assert b['ids']==report['source'][name]['bounded']['ids']
        report[mode]=r
    for mode in ('mpsify','TorchDevice'):
        r=read(OUT/(mode+'.json'))
        assert r==dict(adapter=mode,stage='import',missing='triton')
        report[mode]=r
    (ROOT/'evidence/round68/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
