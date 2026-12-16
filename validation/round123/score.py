"""Assemble or verify compiler transfer measurements without network access."""
from pathlib import Path
import hashlib
import json
import re
from statistics import median
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/round123'
FILE=ROOT/'evidence/round123/results.json'
BASE='405b5100bab88a856ff37eae1fc8bc77d03a2a0a'


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files(folder):
    return {str(p.relative_to(folder)):digest(p) for p in sorted(folder.rglob('*'))
            if p.suffix in ('.py','.cu','.metal','.cuh','.h','.cpp')}


def check(data):
    before=data['before']
    assert len(before)==13 and all(before.values())
    assert 'ballot_sync' in before['compact'] and 'activemask' in before['votes']
    assert all(before[f'bf16_{i}']=='Unsupported assembly' for i in (0,2,4,6))
    warp=data['warp']
    assert [r['width'] for r in warp['rows'] if r['exact']]==[32,96,256,512]
    assert sum(r['warps'] for r in warp['rows'])==364 and len(warp['errors'])==2
    nv=data['nvrtc']
    assert nv['version']=='12.6' and nv['executed'] is False and len(nv['rows'])==9
    for stem in ('vote','compact','split'):
        sha=digest(HERE/'callers'/(stem+'.cu'))
        assert [x['arch'] for x in nv['rows'] if x['source']==sha]==[75,89,90]
    matrix=data['matrix']
    assert len(matrix['rows'])==16 and all(r['max_abs']==0 for r in matrix['rows'])
    assert matrix['counts']['compiler/llvm_metal']==32
    assert len(matrix['reports'])==16 and all(r['exact'] for r in matrix['reports'])
    for r in matrix['reports']:
        assert (r['selected']=='matrix')==(min(r['speedups'])>=1.05)
    for stage in ('1','3'):
        rows=data['dynamic-'+stage]
        assert len(rows)==12 and all(r['l2']==0 for r in rows)
        assert len({(r['m'],r['k'],r['n'],r['t'],r['w'],r['dtype']) for r in rows})==12
    mtp=data['mtp']
    assert mtp['source']=='2c8084f83c8842873f2ca3cbd9a51e020dafbbd0d136d94893f09b88091084f6'
    assert mtp['calls']['compiler/llvm_metal']==36
    assert len({(r['n'],r['d'],r['dtype']) for r in mtp['rows']})==18
    assert all(len(r['errors'])==3 and max(r['errors'])<1e-5 for r in mtp['rows'])
    indexed=data['indexed']
    assert len(indexed['rows'])==9 and indexed['rejected']==6
    assert max(r['l2'] for r in indexed['rows'])<.002
    for mode in ('source','dynamic'):
        for label,cases,calls,errors in [('dispatch',8,16,2),('interop',4,4,6)]:
            r=data[label+'-'+mode]
            assert len(r['rows'])==cases and all(t['exact'] for t in r['rows'])
            assert r['calls']['compiler/llvm_metal']==calls and len(r['errors'])==errors
        assert all(t['alias'] for t in r['rows']) and r['calls']['cupy/dlpack_export']==13
        assert 'cupy/from_host' not in r['calls'] and 'cupy/to_host' not in r['calls']
        for prefix in ('','wheel-'):
            report=data[prefix+'cli-'+mode]
            assert report['device']=='mps'
            c=report['calls']
            assert c['compiler/llvm_metal']==4 and c['compiler/indexed_attention']==1
            assert c['cupy/dlpack_import']==c['cupy/dlpack_export']==1
            native=data['native-'+prefix+mode]
            assert native['device']=='mps' and native['version']=='2.14.0' and native['mode']==mode
            assert native['fallback']=='0' and native['exact'] and native['both'] and native['copies']==10
    for key in ('before','after','wheel'):
        pages=data['pages-'+key]
        assert pages['calls']['flash_attn_kvcache/compiled_lse']==72
        if key!='before':
            assert pages['calls']['compiler/physical_cache']==72 and pages['calls']['compiler/rotary_pair']==48
        assert [r['n'] for r in pages['rows']]==[0,251,254,4094,16382,32768]
        for r in pages['rows']:
            assert r['compared']==(key!='before') and len(r['ms'])==10 and min(r['ms'])>0
            assert r['median']==median(r['ms'])
    for key in ('after','wheel'):
        ratios=[a['median']/b['median'] for a,b in zip(data['pages-before']['rows'],data['pages-'+key]['rows'])]
        print(key,'median cache speed ratio',round(median(ratios),3))


def main(saved):
    if not __debug__:
        raise RuntimeError('Enable Python assertions')
    runtime=files(ROOT/'metalport')
    if saved:
        archive=read(FILE)
        data=archive['results']
    else:
        temp=ROOT/'.cache/round123'
        assert files(temp/'before/metalport')==read(ROOT/'evidence/round122/results.json')['runtime']
        assert files(temp/'unpacked/metalport')==runtime
        for prefix in ('','wheel-'):
            log=(OUT/(prefix+'tests.log')).read_text()
            assert re.search(r'Ran 550 tests .*\n\nOK\n',log)
            assert log.count('(test_compiler_transfer.')==13
        data={p.stem:read(p) for p in sorted(OUT.glob('*.json'))
              if p.stem not in ('dynamic','dynamic-default') and not p.stem.startswith('retest-')}
        for p in OUT.glob('retest-cli-*.json'):
            assert read(p)==data[p.stem.replace('retest-','wheel-')]
    check(data)
    evidence=dict(runtime=runtime,validation=files(HERE),tests=files(ROOT/'tests'),
                  per_build=550,base=BASE,device='Apple M5',fallback=False,
                  torch='2.9.1',llvmlite='0.48.0',triton='3.5.1',results=data)
    if saved:
        assert evidence==archive,'Local files differ from the recorded revision'
    else:
        FILE.parent.mkdir(exist_ok=True,parents=True)
        FILE.write_text(json.dumps(evidence,indent=2,allow_nan=False)+'\n')
    print('Verified 13 baseline rejections, 40 matrix cases, 36 vLLM launches and 550 tests per build')


if __name__=='__main__':
    main('--saved' in sys.argv)
