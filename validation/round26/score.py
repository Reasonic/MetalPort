"""Check the wheel, numerical outcomes, competitor failures and previous model outputs."""
from pathlib import Path
import hashlib
import json
import re
import zipfile

import numpy as np

from fixtures import ROOT, OUT, PIN


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime(root):
    return {p.name:sha(p) for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    cache=ROOT/'.cache/round26'
    prior=read(ROOT/'evidence/round25/results.json')
    assert runtime(cache/'before')==prior['runtime']
    assert re.search(r'Ran 190 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    wheel=next((cache/'package/wheels').glob('*.whl'))
    with zipfile.ZipFile(wheel) as z:
        payload={k[10:]:hashlib.sha256(z.read(k)).hexdigest() for k in z.namelist() if k.startswith('metalport/')}
    assert payload==runtime(ROOT)
    report=dict(runtime=payload,tests=190,host=prior['host'],wheel_sha256=sha(wheel),source_sha256=PIN,
                before=read(OUT/'before.json'),competitors=prior['competitors'],regressions={})
    for name in report['competitors']:
        trial=read(OUT/(name+'.json'))
        assert trial['shim_first'] and trial['error']=="No module named 'cupy'"
        report[name]=trial
        other=read(ROOT/f'outputs/round25/shimfirst/{name}/reg_cuda/status.json')
        assert other['error']==prior['failures'][name]['error']
        report[name]['raft_shim_first']=other
    for mode in ('source','dynamic'):
        probe=read(OUT/f'{mode}.json')
        assert probe['device']=='mps' and probe['fallback']=='0' and probe['calls']['cupy.pointwise/torch']==82
        assert len(probe['rows'])==9 and all(r['exact'] for r in probe['rows'])
        report[mode]=probe
        folder=OUT/('six-'+mode)
        prev=ROOT/'outputs/round22'/folder.name
        trial=read(folder/'results.json')
        assert trial['wheel_sha256']==sha(wheel) and trial['device']=='mps' and trial['placement']==mode
        for file in prev.iterdir():
            if file.suffix in ('.txt','.flo','.png'):
                assert sha(file)==sha(folder/file.name)
                check=trial['models'][file.stem]['placement_check']
                assert not check['implicit_fallback'] and check['synchronized'] and check['mps_input_weight_output']
                report['regressions'][mode+'/'+file.stem]=dict(sha256=sha(file),placement=check)
        for key in ('cuda','splat'):
            base=ROOT/'outputs/round19'
            path=Path(key)/'RubberWhale'/mode
            row=read(base/'coverage26'/path/'status.json')
            assert row['device']=='mps' and row['fallback']=='0' and row['exit']==0
            assert row['calls']==read(base/'current'/path/'status.json')['calls']
            assert row['calls']['splat/metal' if key=='cuda' else 'grid_input/metal']==6
            a,b=[np.load(base/tag/path/'result.npy',allow_pickle=False) for tag in ('coverage26','current')]
            assert a.shape==b.shape
            error=float(np.abs(a-b).max())
            assert error<1e-5
            report['regressions'][mode+'/'+key]=dict(max_abs=error,device=row['device'],calls=row['calls'])
    assert len(report['regressions'])==16
    (ROOT/'evidence/round26/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Verified 18 launch cases, 16 regression cases and',len(payload),'wheel files')


if __name__=='__main__':
    main()
