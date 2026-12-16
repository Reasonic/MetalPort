"""Recheck compiler evidence, optionally without GPU or local build trees."""
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round121'
HERE=ROOT/'validation/round121'
FILE=ROOT/'evidence/round121/results.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files(directory):
    return {str(f.relative_to(directory)):digest(f) for f in sorted(directory.rglob('*'))
            if f.suffix in ('.py','.cu','.metal')}


def read(path):
    return json.loads(path.read_bytes())


def main(saved):
    prior=read(ROOT/'evidence/round120/results.json')
    current=files(ROOT/'metalport')
    assert prior['runtime'].keys()<=current.keys()
    if saved:
        archived=read(FILE)
        data=archived['results']
    else:
        assert files(ROOT/'.cache/round121/before')==prior['runtime']
        assert files(ROOT/'.cache/round121/unpacked/metalport')==current
        for prefix in ('','wheel-'):
            log=(OUT/(prefix+'tests.log')).read_text()
            assert re.search(r'Ran 521 tests .*\n\nOK\n',log)
            assert 'test_bad_geometry (test_compiler.' in log and 'test_transaction (test_llvm_backend.' in log
        data={p.stem:read(p) for p in sorted(OUT.glob('*.json'))}
    before=data['before']
    assert {n for n,v in before.items() if not v}=={'mirror','rearrange'}
    assert len(before)==13
    kernels=data['kernels']
    assert kernels['rejections']==8 and kernels['untouched']
    nv=data['nvrtc']
    assert nv['version']=='12.6' and not nv['executed'] and len(nv['rows'])==24
    assert len(kernels['rows'])==6
    assert len(data['atomics'])==3
    assert all(t['exact'] and t['rejections']==5 for t in data['atomics'])
    for file in ('dynamic','histogram'):
        sha=digest(HERE/'callers'/(file+'.cu'))
        assert [v['arch'] for v in nv['rows'] if v['source']==sha]==[75,89,90]
    for key,row in kernels['rows'].items():
        assert row['source'] in {digest(p) for p in (HERE/'callers').glob('*.cu')}
        assert [v['arch'] for v in nv['rows'] if v['source']==row['source']]==[75,89,90]
        assert [r['n'] for r in row['trials']]==[1,17,385]
        for t in row['trials']:
            assert t['median']==median(t['times'][1:]) and 0<=t['l2']<1e-6
    assert data['jit']==data['triton']
    triton=data['jit']
    assert triton['source']==digest(HERE/'callers/triton121.py')
    assert len(triton['rows'])==9 and triton['counts']['compiler/llvm_metal']==18
    assert len(data['extensions']['rows'])==36 and data['extensions']['counts']['compiler/llvm_metal']==74
    assert max(r['max_abs'] for r in data['extensions']['rows'])<1e-6
    assert len(data['cupy'])==6 and max(t['max_abs'] for t in data['cupy'])<2e-5
    assert len(data['attention'])==24
    for t in data['attention']:
        assert t['median']==median(t['ms'][1:]) and t['l2']<{
            'torch.float32':4e-6,'torch.float16':.001,'torch.bfloat16':.006}[t['dtype']]
    vision=data['vision']
    assert vision['source']=='a746219f931c1de97632e861ed16d4ae15d184a9c6a9cf69d34783703a5ac07f'
    assert len(vision['rows'])==9 and vision['counts']['compiler/llvm_metal']==27
    assert all(t['rotary_max']==0 and t['attention_l2']<.004 for t in vision['rows'])
    for mode in ('dynamic','source','wheel-jit'):
        cli=data['cli-'+mode]
        assert cli['device']=='mps' and cli['calls']['compiler/llvm_metal']==6
        assert cli['calls']['compiler/fx_attention']==cli['calls']['cupy/resident_tensor']==1
    for mode in ('source','dynamic','wheel-source','wheel-dynamic'):
        r=data['native-'+mode]
        assert r['fallback']=='0' and r['both'] and r['exact'] and r['copies']==10
    report=dict(runtime=current,host=prior['host'],tests=521,wheel_tests=521,results=data,
                validation=files(HERE),build=digest(ROOT/'pyproject.toml'),
                compiler=dict(clang='Apple Clang 21.0.0',llvmlite='0.48.0',triton='3.5.1',vllm='0.35.0+cpu'))
    if saved:
        assert report==archived
    else:
        FILE.parent.mkdir(exist_ok=True,parents=True)
        FILE.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Verified compiler evidence, 8 CUDA programs, 9 vision cases, 24 attention cases, 521 tests per build')


if __name__=='__main__':
    assert sys.argv[1:] in ([],['--saved'])
    main(bool(sys.argv[1:]))
