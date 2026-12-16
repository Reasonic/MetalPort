import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round55'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round54/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round55/before')
    assert re.search(r'Ran 265 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=265)
    import numpy as np
    assert report['runtime']==prev['runtime']
    report['suite_round']=54
    report['reconstruction']=r=read(OUT/'reconstruction.json')
    assert r['ref']==prev['source']['frames_sha256'] and r['fallback']=='0' and r['device']=='mps'
    assert r['psnr']>30 and len(r['per_frame_mae'])==9
    base=read(ROOT/'evidence/round51/results.json')['clip-source']
    for mode in ('native','source'):
        data=read(OUT/f'clip-{mode}.json')
        assert all(base[k]==data[k] for k in ('seed','steps','shape','guidance','device','fallback','vae'))
        assert data['dit']==('torch.bfloat16' if mode=='native' else 'torch.float16')
        file=OUT/f'clip-{mode}.npy'
        assert hashlib.sha256(file.read_bytes()).hexdigest()==data['output_sha256']
        data['exact_to_bf16_source']=base['output_sha256']==data['output_sha256']
        data['mae_to_bf16_source']=float(np.abs(np.load(file)-np.load(ROOT/'outputs/round51/clip-source.npy')).mean())
        report[mode]=data
    (ROOT/'evidence/round55/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
