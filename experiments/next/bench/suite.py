"""Original six demos under isolated third-party runtimes or a next-tree snapshot."""
from pathlib import Path
import sys, os, json, tempfile, subprocess, time, zipfile
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root))
import validate_real as v
out=root/'outputs/next'
python=sys.executable
if __name__=='__main__':
    out.mkdir(exist_ok=True,parents=True)
    if 'local' in sys.argv:
        snap=out/'runtime.zip'
        with zipfile.ZipFile(snap,'w') as z:
            for f in sorted((root/'metalport').iterdir()):
                if f.suffix in ['.py','.metal','.cu']:
                    z.write(f,f.relative_to(root))
        for mode in ('dynamic','source'):
            path=out/('six-'+mode)
            if (path/'results.json').exists():continue
            cmd=[python,'-B','validate_real.py','--device','mps','--placement',mode,
                 '--wheel',str(snap),'--out',str(path)]
            if mode=='source':cmd+=['--tune-metal']
            subprocess.run(cmd,check=True)
    if 'others' in sys.argv:
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            v.stage(base,False)
            img=base/'images'
            for model in v.MODELS:
                work=base/model
                if model=='nano':
                    subprocess.run([python,'-B','data/shakespeare_char/prepare.py'],cwd=work,check=True,capture_output=True)
                for rt in ['TorchDevice','mpsify']:
                    target=out/'six-others'/model/rt
                    if (target/'status.json').exists():continue
                    target.mkdir(exist_ok=True,parents=True)
                    env=dict(os.environ,TORCH_HOME=str(base/'hub'),PYTHONDONTWRITEBYTECODE='1',
                        TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',PYTORCH_ENABLE_MPS_FALLBACK='0',OMP_NUM_THREADS='1',
                        VECLIB_MAXIMUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(root/'.cache/compare'/rt))
                    if model=='nano':
                        args=['sample.py','--seed=108','--num_samples=1','--max_new_tokens=100','--start=KING']
                    else:
                        args=['run.py']
                        if model=='hed':args+=['--in',img/'sample.png']
                        else:
                            prefix='un-' if model=='unflow' else ''
                            a,b=('frame10','frame11') if model=='sepconv' else ('one','two')
                            args+=['--one',img/(prefix+a+'.png'),'--two',img/(prefix+b+'.png')]
                        args+=['--out',target/(model+('.flo' if model in v.FLOW else '.png'))]
                    probe=v.MPS_PROBE.replace('runpy.run_module("metalport", run_name="__main__", alter_sys=True)',
                        'import '+rt+'\n    sys.argv.pop(0)\n    runpy.run_path(sys.argv[0],run_name="__main__")')
                    t=time.perf_counter()
                    proc=subprocess.run([python,'-B','-c',probe,target/'layers.json',*args],cwd=work,env=env,text=True,capture_output=True)
                    status={'exit':proc.returncode,'wall_s':time.perf_counter()-t}
                    (target/'stderr.log').write_text(proc.stderr)
                    (target/'stdout.log').write_text(proc.stdout)
                    if proc.returncode:status['error']=proc.stderr.strip().splitlines()[-1][:230] if proc.stderr else 'aborted'
                    elif model=='hed':
                        status['matches']=v.digest(target/'hed.png')==v.digest(root/'evidence/dynamic-mps/hed.png')
                    elif model=='nano':
                        text=proc.stdout.split('meta.pkl...\n')[-1].split('\n---------------')[0]
                        status.update(characters=len(text),starts=text.startswith('KING'))
                    (target/'status.json').write_text(json.dumps(status))
                    print(model,rt,status,flush=True)
                    for k,h in v.LOCK.items():
                        if k.endswith('.py'):v.check(base/k,h)
