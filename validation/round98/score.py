import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round98'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round97/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round98/before')
    assert re.search(r'Ran 381 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=381,before=read(OUT/'before.json'))
    from statistics import median
    assert re.search(r'Ran 381 tests .*\n\nOK\n',(OUT/'wheel-tests.log').read_text())
    assert runtime(ROOT/'.cache/round98/unpacked')==report['runtime']
    report['wheel_tests']=381
    changed={k for k,v in report['runtime'].items() if prev['runtime'].get(k)!=v}
    assert changed=={'sharding.py','streams.py','vector.py','queue_bridge.py','compat.py','cupy_plan.py',
                     '__init__.py','cupy_ops.py','infer_attention.py','vector_plan.py','aten_binding.py','placement.py'}
    assert set(prev['runtime'])<=set(report['runtime'])
    assert report['before']=={'batch_fp8':False}
    report['stream_build']='08187d9e0fba026dc8217405802ab5381dc88d90'
    results={file.stem:read(file) for file in OUT.glob('*.json') if file.stem!='before'}
    assert results['extension-before']['aten']==False and results['extension-before']['raw_review']>0
    assert results['bias-before']['rejected'] and results['tune-before']['review']>0
    for competitor in ('mpsify','TorchDevice'):
        assert results[f'extension-{competitor}']==dict(missing=['cupy','unregistered_op'])
        assert results[f'tune-{competitor}']==dict(missing='triton')
        assert results[f'bias-{competitor}']==dict(missing='flashinfer')
    old=read(ROOT/'evidence/round68/results.json')
    ratios={}
    def get(key,mode,device='mps'):
        r=results[key]
        assert (r['device'],r['mode'],r['fallback'])==(device,mode,'0')
        return r
    for mode in ('source','dynamic'):
        for rank in (0,1):
            r=get(f'deep-{mode}-{rank}',mode,'cpu' if rank else 'mps')
            assert r['rank']==rank and r['calls']['sharding/gloo_all_reduce']==90
            assert r['calls']['sharding/gloo_manifest']==2 and r['calls']['sharding/gloo_load']==18
            if not rank:
                for case in ('v3','r1'):
                    c=r[case]
                    assert c['ids']==sorted(old[mode][case]['bounded']['ids'][-1])+[-1]
                    assert c['cpu_l2']<1e-4 and c['local_l2']<1e-4 and c['prefix_exact'] and c['routes_exact']
                    assert c['rejected']==2 and c['median_ms']==[median(c[k]) for k in ('local_ms','split_ms')]
        for prefix in ('','wheel-'):
            r=get('streams-'+prefix+mode,mode)
            assert r['version']=='2.14.0' and r['exact'] and r['copies']==10 and 0<r['both']<=r['pending']<=6
            assert len(r['timing'])==6 and min(r['timing'])>0
            assert r['median']==[median(v) for v in zip(*r['warm'])]
            assert r['calls']['stream/native_pool']==2 and r['calls']['stream/native_wait']==22
            assert r['calls']['memory/pinned']==20 and r['calls']['stream/native_retain']==26
            base,allocated,cached,free,reset=r['memory']
            assert allocated[0]>base[0] and allocated[1]>base[1] and cached[1]==allocated[1]
            assert cached[0]==base[0] and free[1]<cached[1] and free[2:]==allocated[2:] and reset[:2]==reset[2:]
        for key,count in [('tune',20),('extension',12),('bias',26),('bias-isolated',26)]:
            r=get(key+'-'+mode,'isolated-'+mode if key=='bias-isolated' else mode)
            rows=r['rows']
            assert len(rows)==count
            for row in rows:
                assert row['median']==[median(s) for s in row['warm']]
                assert all(min(s)>0 for s in row['warm'])
                if key.startswith('bias'):
                    assert row['l2']<.005
                    if key=='bias-isolated':
                        assert min(row['peak'])>0
                else:
                    assert row['exact']
            if key=='extension':
                assert r['rejected']==13 and r['calls']['cupy/current_stream']==36 and r['calls']['aten/checked']==224
                assert r['sha256']=='45fd292b9cdb7afd06b6e94495772e942014de2759414b0dee8a96c129064400'
            elif key=='tune':
                assert r['calls']['triton/tune']==10 and r['calls']['triton/tune_hit']==150
                assert r['calls']['triton/tuned_metal']==160
            else:
                assert r['calls']['flashinfer/alibi']==104
            for label,i,j in ([('aten',0,1),('raw',2,3)] if key=='extension' else [(key,0,2 if key=='tune' else 1)]):
                v=[row['median'][i]/row['median'][j] for row in rows if len(row['median'])>j]
                ratios[label+'-'+mode]=dict(count=len(v),wins=sum(a>1 for a in v),median=median(v))
    report.update(results=results,ratios=ratios)
    print(ratios)
    (ROOT/'evidence/round98/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
