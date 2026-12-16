"""Check the archived measurements or assemble them from local M5 runs."""
from pathlib import Path
import hashlib
import json
import re
from statistics import median
import sys

ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'validation/round122'
OUT=ROOT/'outputs/round122'
FILE=ROOT/'evidence/round122/results.json'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def files(folder):
    return {str(p.relative_to(folder)):digest(p) for p in sorted(folder.rglob('*'))
            if p.suffix in ('.py','.metal','.cu')}


def read(p):
    return json.loads(p.read_bytes())


def check(data):
    before=data['before']
    assert len(before)==13 and all(before.values())
    assert 'atomicCAS' in before['elect'] and '__shfl_down_sync' in before['warp_sum']
    cuda=data['cuda']
    assert cuda['cas_trials']==6 and cuda['negative']==5
    assert cuda['rows']==[dict(width=w,blocks=23,exact=True) for w in (32,64,128,512)]
    nv=data['nvrtc']
    assert nv['version']=='12.6' and not nv['executed'] and len(nv['rows'])==9
    for file in ('shared','shuffle','cas'):
        sha=digest(HERE/'callers'/(file+'.cu'))
        assert [v['arch'] for v in nv['rows'] if v['source']==sha]==[75,89,90]
    tiles=data['tiles']
    assert len(tiles)==15 and {t['warps'] for t in tiles if not t['m']}=={2,4,8}
    assert all(0<t['shared']<=12288 and t['max_abs']<=(0 if t['m'] else 1e-4) for t in tiles)
    assert data['bundle']['compiler/llvm_metal']==7
    auto=data['autotune']
    assert auto['counts']['compiler/tuning_trial']==6 and auto['counts']['compiler/tuning_hit']==2
    assert [r['n'] for r in auto['rows']]==[97,100019]
    for r in auto['rows']:
        assert len(r['times'])==3 and min(r['times'])[1]==r['best']
    for run in ('pilot','repeat','bench'):
        assert {(r['n'],r['count']) for r in data[run]}=={(m,n) for m in (16,32) for n in (128,4096)}
        for r in data[run]:
            a,b=r['ms']
            assert len(a)==len(b)==12 and min(a+b)>0 and r['speed']==median(a)/median(b)
            assert r['equal'] and max(r['l2'])<1e-6
            if run=='bench':
                s=r['selection']
                assert s['exact'] and len(s['speedups'])==2
                assert (s['selected']=='matrix')==(min(s['speedups'])>=1.05)
    host=data['host']
    assert host['calls']['compiler/llvm_metal']==12 and len(host['hashes'])==2
    assert [r['n'] for r in host['rows']]==[1,17,65549] and max(r['gelu_max'] for r in host['rows'])<1e-6
    assert data['raw']['exact']==6 and data['raw']['negative']==4
    for mode in ('source','dynamic'):
        row=data['queues-'+mode]
        assert row['exact'] and row['stale_rejected'] and row['build']=='2.14.0'
        c=row['calls']
        assert c['compiler/llvm_metal']==16 and c['stream/native_record']==24 and c['stream/native_wait']==16
        for prefix in ('','wheel-'):
            q=data['native-'+prefix+mode]
            assert q['device']=='mps' and q['fallback']=='0' and q['version']=='2.14.0'
            assert q['exact'] and q['both'] and q['copies']==10 and q['mode']==mode
    for dtype,a,b,c in [('torch.float32',2e-6,4e-6,3e-6),('torch.float16',.002,.006,.001),
                         ('torch.bfloat16',.012,.04,.006)]:
        flex=[r for r in data['flex'] if r['dtype']==dtype]
        assert {(r['m'],r['n']) for r in flex}=={(17,79),(65,127),(137,301)}
        assert all(r['l2']<a and max(r['peak'],r['lse'])<b for r in flex)
        cache=[r for r in data['cache'] if r['dtype']==dtype]
        assert len({(r['paged'],r['interleaved']) for r in cache})==4
        assert all(r['l2']<c and max(r['k_error'],r['lse_error'])<2*c for r in cache)
    assert data['cli']['device']=='mps'
    calls=data['cli']['calls']
    assert calls['compiler/llvm_metal']==6 and calls['compiler/fx_attention']==1


def main(saved):
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled')
    runtime=files(ROOT/'metalport')
    if saved:
        archive=read(FILE)
        data=archive['results']
    else:
        base=ROOT/'.cache/round122'
        assert files(base/'before/metalport')==read(ROOT/'evidence/round121/results.json')['runtime']
        assert files(base/'unpacked/metalport')==runtime
        for prefix in ('','wheel-'):
            log=(OUT/(prefix+'tests.log')).read_text()
            assert re.search(r'Ran 537 tests .*\n\nOK\n',log)
            assert 'test_ambiguous_export (test_compiler_advanced.' in log
            assert 'test_subwarp_boundaries (test_compiler_advanced.' in log
            assert 'test_signed_atomic_extrema (test_compiler_advanced.' in log
        data={p.stem:read(p) for p in sorted(OUT.glob('*.json')) if not p.stem.startswith('cli-')}
        for report in OUT.glob('cli-*.json'):
            assert read(report)==data['cli']
    check(data)
    evidence=dict(runtime=runtime,validation=files(HERE),tests=files(ROOT/'tests'),per_build=537,
                  base='3617d1f15c5d568e6983758210285c9b7fb88f02',device='Apple M5',fallback=False,
                  torch='2.9.1',llvmlite='0.48.0',triton='3.5.1',results=data)
    if saved:
        assert evidence==archive, 'Local files differ from this measurement'
    else:
        FILE.parent.mkdir(exist_ok=True,parents=True)
        FILE.write_text(json.dumps(evidence,indent=2,allow_nan=False)+'\n')
    print('Verified 13 prior rejections, 7 bundled variants, 21 attention cases and 537 tests per build')


if __name__=='__main__':
    main('--saved' in sys.argv)
