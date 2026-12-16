import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round64'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round63/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round64/before')
    assert re.search(r'Ran 283 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=283,before=read(OUT/'before.json'))
    from statistics import median
    assert report['before']['review']>0
    base=read(ROOT/'evidence/round52/results.json')['qwen-source']
    for mode in ('source','dynamic'):
        for prefix,expected in [('', 'packed_metal'),('staged-','torch')]:
            r=read(OUT/f'{prefix}{mode}.json')
            assert r['mode']==mode and r['device']=='mps' and r['fallback']=='0'
            assert r['source']==report['before']['source']
            assert r['calls']['triton.rows/'+expected]==324 and r['calls']['triton.rows/packed']==324
            assert len(r['rows'])==36
            for row in r['rows']:
                assert max(row['relative_l2'])<(.00001 if row['dtype']=='torch.float32' else .002)
                assert row['native_delta']<.002
                assert len(row['ms'])==2 and all(len(s)==8 and min(s)>0 for s in row['ms'])
                assert row['median_ms']==list(map(median,row['ms']))
            report[prefix+mode]=r
        r=read(OUT/f'generate-{mode}.json')
        assert r['mode']==mode and r['device']=='mps' and r['fallback']=='0'
        assert r['tokens']==base['generated'] and r['sha256']==base['sha256']
        assert r['calls']['triton.rows/packed_metal']==1344 and max(r['relative_l2'])<1e-4
        assert len(r['warm_ms'])==3 and all(len(s)==6 and min(s)>0 for s in r['warm_ms'])
        assert r['median_ms']==list(map(median,r['warm_ms']))
        report['generate-'+mode]=r
    for mode in ('mpsify','TorchDevice'):
        r=read(OUT/f'{mode}.json')
        assert r['missing']=='triton'
        report[mode]=r
    (ROOT/'evidence/round64/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
