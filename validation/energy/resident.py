"""Sequential power trials using existing HED and Softmax Splatting controls."""
import os
from pathlib import Path
import subprocess
import sys

from meter import steady

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'validation/round19'), str(ROOT)]
import benchmark_hed as hed
import run as suite


def order():
    modes = ['native','source','mpsify','TorchDevice']
    for i, block in enumerate([modes, modes[::-1], modes[2:]+modes[:2]]):
        for mode in block:
            yield i,'hed',mode
        for mode in (['source','calibrated'] if i != 1 else ['calibrated','source']):
            yield i,'splat',mode


def worker(k, mode, path):
    if k=='hed':
        report=hed.trial(mode,path,meter=steady)
        assert len(report['convolution_outputs'])==19
        if mode in hed.PINS:
            assert Path(sys.modules[mode].__file__).resolve().is_relative_to(ROOT/'.cache/compare'/mode)
        suite.write(path,report)
    else:
        import bench
        bench.worker('cuda',mode,path,meter=steady)
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'


def run(dest):
    dest.mkdir(parents=True,exist_ok=True)
    lock=suite.read(ROOT/'real.lock.json')
    for name in ('hed/run.py','images/sample.png','hub/hub/checkpoints/hed-bsds500'):
        assert suite.sha(hed.CACHE/name)==lock[name]['sha256']
    suite.prepare()
    for i,k,mode in order():
        out=dest/f'{k}-{i}-{mode}.json'
        if out.exists():continue
        if k=='hed':
            where=dict(os.environ,PYTHONPATH=str(ROOT/'.cache/compare'/mode) if mode in hed.PINS else '',
                       TORCH_HOME=str(hed.CACHE/'hub'),TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',
                       PYTORCH_ENABLE_MPS_FALLBACK='0',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
            cwd=ROOT
        else:
            where=suite.env('cuda',mode,'resident')
            cwd=suite.src('cuda')
        temp=dest/(out.stem+'.partial')
        p=subprocess.run([sys.executable,'-B',__file__,'worker',k,mode,temp],env=where,
                         cwd=cwd,text=True,capture_output=True,timeout=100)
        out.with_suffix('.log').write_text(p.stdout+'\n'+p.stderr)
        if p.returncode:
            print(out.stem,p.stderr[-700:],flush=True)
            continue
        energy=suite.read(temp)['energy']
        temp.replace(out)
        print(out.stem, energy['items'], '%.2f W %.3f J/item %.1f items/Wh' %
              (energy['watts'],energy['joules_per_item'],energy['items_per_wh']), flush=True)


if __name__=='__main__':
    if sys.argv[1]=='worker':
        worker(*sys.argv[2:4],Path(sys.argv[4]))
    else:
        run(Path(sys.argv[1]).resolve())
