from pathlib import Path
import sys
import os
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/round43'
ORDERS=[['native','source','dynamic','mpsify','TorchDevice'],
        ['TorchDevice','mpsify','dynamic','source','native'],
        ['dynamic','mpsify','native','TorchDevice','source']]


def run(case):
    if (OUT/(case+'.json')).exists():
        return
    env=dict(os.environ,HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTORCH_ENABLE_MPS_FALLBACK='0',
             PYTHONPATH=str(ROOT)+':'+str(ROOT/'.cache/t2v-env'))
    with (OUT/(case+'.log')).open('w') as log:
        proc=subprocess.run([sys.executable,'-B',str(HERE/'generate.py'),case],
                            env=env,stdout=log,stderr=subprocess.STDOUT,timeout=240)
    print(case,proc.returncode,flush=True)
    if proc.returncode and case.split('-')[0] in ('cpu','source','dynamic','native'):
        raise SystemExit(proc.returncode)


if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='alternate':
            for i in range(3):
                for mode in (['native','TorchDevice'] if i%2==0 else ['TorchDevice','native']):
                    if i and not (OUT/(mode+'-alternate-0.json')).exists():
                        continue
                    run(f'{mode}-alternate-{i}')
        elif arg=='matched':
            for i,order in enumerate(ORDERS):
                for mode in order:
                    if i and not (OUT/(mode+'-0.json')).exists():
                        continue
                    run(f'{mode}-{i}')
        else:
            run(arg)
