import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round66'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round65/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round66/before')
    assert re.search(r'Ran 290 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=290,before=read(OUT/'before.json'))
    from statistics import median
    from extract import extract,OPS,FILES
    digest=extract()
    report['inputs']=FILES
    assert report['before']==dict(absent=list(OPS),sha256=digest)
    for mode in ('mpsify','TorchDevice'):
        r=read(OUT/(mode+'.json'))
        assert r==report['before']
        report[mode]=r
    base=read(ROOT/'evidence/round52/results.json')['qwen-source']
    for mode in ('native','source','dynamic'):
        for prefix,count,calls in [('long-',60,60),('short-',15,30),('interleaved-',15,6)]:
            r=read(OUT/(prefix+mode+'.json'))
            assert r['mode']==mode and r['device']=='mps' and r['fallback']=='0'
            assert len(r['rows'])==count
            if mode!='native':
                assert r['calls']['attention/long_cache_mask']==calls
                for row in r['rows']:
                    assert max(row.get('errors',[row.get('error')]))<.01
            report[prefix+mode]=r
        if mode=='native':
            continue
        for prefix in ('','staged-'):
            r=read(OUT/f'{prefix}{mode}.json')
            assert r['sha256']==digest and len(r['rows'])==18
            assert r['device']=='mps' and r['fallback']=='0' and r['mode']==mode
            assert r['calls']['paged_cache/write']==r['calls']['paged_cache/write_flash']==18
            assert r['calls']['paged_cache/attention_v1']==108
            assert r['calls'].get('paged_cache/decode_metal',0)==(0 if prefix else 108)
            assert r['calls'].get('paged_cache/scatter_metal',0)==(0 if prefix else 36)
            for row in r['rows']:
                assert row['cache_exact'] and max(row['relative_l2'])<{
                    'torch.float32':1e-5,'torch.float16':.002,'torch.bfloat16':.013}[row['dtype']]
                assert len(row['warm_ms'])==2 and all(len(a)==5 and min(a)>0 for a in row['warm_ms'])
                assert row['median_ms']==list(map(median,row['warm_ms']))
            report[prefix+mode]=r
            g=read(OUT/f'{prefix}generate-{mode}.json')
            assert g['sha256']==digest and g['mode']==mode and g['device']=='mps' and g['fallback']=='0'
            assert g['tokens']==base['generated'] and g['weights']==base['sha256']
            assert g['calls']['paged_cache/write']==56 and g['calls']['paged_cache/attention_v1']==49
            assert g['calls'].get('paged_cache/decode_metal',0)==(0 if prefix else 49)
            assert max(g['relative_l2'])<1e-4 and all(len(v)==6 for v in g['warm_ms'])
            assert g['median_ms']==list(map(median,g['warm_ms']))
            report[prefix+'generate-'+mode]=g
        ratios=[]
        for a,b in zip(report['staged-'+mode]['rows'],report[mode]['rows']):
            assert all(a[k]==b[k] for k in ('dtype','block','dim','group','lengths','alibi'))
            ratios.append(a['median_ms'][1]/b['median_ms'][1])
        report['ratio-'+mode]=dict(median=median(ratios),faster=sum(x>1 for x in ratios))
    for mode in ('native','guarded'):
        r=read(OUT/f'probe-{mode}.json')
        assert len(r)==54 and (mode=='native' or max(v['relative_l2'] for v in r)<.01)
        report['probe-'+mode]=r
    (ROOT/'evidence/round66/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
