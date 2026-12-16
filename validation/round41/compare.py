import subprocess
import sys
import os
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/round41'
orders=[['native','source','dynamic','mpsify','TorchDevice'],['TorchDevice','mpsify','dynamic','source','native'],
        ['dynamic','mpsify','native','TorchDevice','source']]


def run(mode,name):
    if (OUT/('fixed-'+name+'.json')).exists():
        return
    p=ROOT/'.cache/round41/before' if 'before' in name else ROOT
    extra=':'+str(ROOT/'.cache/round41/extra') if mode=='TorchDevice' else ''
    with (OUT/('fixed-'+name+'.log')).open('w') as log:
        proc=subprocess.run([sys.executable,'-B',str(HERE/'segment.py'),name],stdout=log,stderr=subprocess.STDOUT,
            env=dict(os.environ,PYTHONPATH=str(p)+extra,PYTORCH_ENABLE_MPS_FALLBACK='0',HF_HUB_OFFLINE='1'),timeout=120)
    print(name,proc.returncode,flush=True)


if __name__=='__main__':
    for part in sys.argv[1:]:
        if part=='cpu':
            run('cpu','cpu')
        elif part=='before':
            for mode in orders[0]:
                run(mode,mode+'-before')
        elif part=='corrected':
            for i,order in enumerate(orders):
                for mode in order:
                    if mode in ('source','dynamic'):
                        run(mode,mode+'-sdpa-'+str(i))
        elif part=='eager':
            for i,order in enumerate(orders):
                for mode in order:
                    run(mode,mode+'-eager-'+str(i))
        else:
            raise ValueError(part)
