"""Score matched generation on the same M5. Reuse the unchanged, tested runtime."""
import hashlib
import json
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round43'


def read(p):
    return json.loads(p.read_bytes())


def main():
    previous=read(ROOT/'evidence/round42/results.json')
    runtime={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'metalport').iterdir())
             if p.suffix in ('.py','.metal','.cu')}
    assert runtime==previous['runtime']
    cpu=read(OUT/'cpu.json')
    r=dict(host=previous['host'],runtime=runtime,tests=previous['tests'],
           competitors=previous['competitors'],cpu=cpu,lock=read(Path(__file__).with_name('lock.json')))
    assert cpu['dtype']=='torch.float32' and cpu['device']=='cpu'
    error="RuntimeError: Expected a 'mps' device type for generator but found 'cpu'"
    if not (OUT/'TorchDevice-0.json').exists():
        assert error in (OUT/'TorchDevice-0.log').read_text()
        r['TorchDevice']=dict(error=error,stage='scheduler noise')
    for key in ('native','source','dynamic','mpsify','TorchDevice','native-alternate','TorchDevice-alternate'):
        if key=='TorchDevice' and key in r:
            continue
        mode=key.split('-')[0]
        trials=[]
        for i in range(3):
            row=read(OUT/f'{key}-{i}.json')
            assert row.get('generator_device','cpu')==('mps' if 'alternate' in key else 'cpu')
            assert row['mode']==mode and row['fallback']=='0' and row['device']=='mps'
            assert row['dtype']=='torch.float16' and row['noise']==cpu['noise'] and row['prompt']==cpu['prompt']
            if key!='TorchDevice-alternate':
                assert row['native']['exact']
            assert row['cpu']['psnr']>40
            assert len(row['ms'])==3 and median(row['ms'])==row['median_ms']
            assert row['intermediates']['decode']['dtype']=='torch.float32'
            assert all(row['intermediates'][key]['dtype']=='torch.float16' for key in ('text','text2','unet'))
            if mode in ('source','dynamic'):
                assert row['calls']['tensor.cuda']==1 and row['calls']['torch.device']>=1
            trials.append(row)
        r[key]=dict(trials=trials,matched=key==mode and all(t['native']['exact'] for t in trials),median_ms=median(t['median_ms'] for t in trials))
        print(key,[round(t['median_ms'],2) for t in trials],round(r[key]['median_ms'],2))
    (ROOT/'evidence/round43/results.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
