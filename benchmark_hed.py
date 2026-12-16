"""Offline paired HED inference. Run each trusted runtime in its own interpreter."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time
from contextlib import nullcontext
from types import ModuleType

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache/compat-real"
PINS = {"mpsify":"3514a37cbecaf533e663fd4926306c1afc80ebc5",
        "TorchDevice":"8314b79d78822817e3db2931bdd035d1526296cc"}
ORDER = ["native","dynamic","mpsify","source","TorchDevice"]


def trial(runtime, path, *, meter=None):
    start = time.perf_counter()
    import numpy as np
    from PIL import Image
    import torch
    sync = torch.mps.synchronize
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0" and torch.backends.mps.is_available()
    sync()
    script = CACHE/"hed/run.py"
    sys.argv = [str(script)]
    mod = ModuleType("hed_model")
    mod.__file__ = str(script)
    ctx = nullcontext()
    if runtime in ("dynamic","source"):
        import metalport
        from metalport.compat import transform
        from metalport.placement import place
        ctx = metalport.enable("mps",root=script.parent,placement=runtime)
        code = transform(script,placement=runtime)[0]
    else:
        if runtime in PINS:
            __import__(runtime)
        code = compile(script.read_bytes(),str(script),"exec")
    with ctx, torch.inference_mode():
        exec(code,mod.__dict__)
        default = str(torch.empty(1).device)
        rgb = np.asarray(Image.open(CACHE/"images/sample.png").convert("RGB"))
        inp = np.ascontiguousarray(rgb[:,:,::-1].transpose(2,0,1).astype(np.float32)*(1.0/255.0))
        x = torch.from_numpy(inp).view(1,3,320,480)
        model = mod.Network()
        def move(obj):
            if runtime=="native":
                return obj.to("mps")
            return place(obj.cuda) if runtime=="source" else obj.cuda()
        net,x = move(model).eval(),move(x)
        def verify(t):
            assert t.device.type=="mps" and t.dtype==torch.float32,(t.device,t.dtype)
        for t in [x,*net.parameters()]:
            verify(t)
        seen = []
        def observe(layer,args,out):
            verify(args[0])
            verify(out)
            seen.append(list(out.shape))
        hooks = [m.register_forward_hook(observe) for m in net.modules() if isinstance(m,torch.nn.Conv2d)]
        sync()
        setup = time.perf_counter()-start
        y = net(x)
        sync()
        verify(y)
        assert seen and y.shape==(1,1,320,480)
        for h in hooks:
            h.remove()
        for _ in range(4):
            y = net(x)
        sync()
        samples = []
        for _ in range(15):
            t0 = time.perf_counter()
            y = net(x)
            sync()
            samples.append(1000*(time.perf_counter()-t0))
        energy = {}
        if meter is not None:
            y, energy["energy"] = meter(lambda: net(x), sync)
        verify(y)
        result = y.cpu().numpy()
        assert np.isfinite(result).all() and result.std()>0.01
        np.save(path.with_suffix(".npy"),result,allow_pickle=False)
        return dict(**energy,setup_s=setup,default_factory_device=default,matched="mps/float32",
                    implicit_mps_fallback=False,convolution_outputs=seen,
                    torch=torch.__version__,resident_ms=samples,median_ms=statistics.median(samples),
                    process_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--sources",type=Path,default=ROOT/".cache/compare")
    p.add_argument("--worker",choices=ORDER)
    args = p.parse_args()
    if args.worker:
        record = trial(args.worker,args.out)
        args.out.write_text(json.dumps(record,indent=2))
        return
    import numpy as np
    lock = json.loads((ROOT/"real.lock.json").read_text())
    for name in ["hed/run.py","images/sample.png","hub/hub/checkpoints/hed-bsds500"]:
        assert hashlib.sha256((CACHE/name).read_bytes()).hexdigest()==lock[name]["sha256"]
    dest = args.out.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    report = dict(pins=PINS,rounds=[])
    for i,order in enumerate([ORDER,ORDER[::-1],ORDER[2:]+ORDER[:2]]):
        rows = {}
        for runtime in order:
            src = args.sources/runtime
            if runtime in PINS and not (src/runtime/"__init__.py").is_file():
                rows[runtime] = dict(error="source unavailable")
                continue
            path = dest/f"{i}-{runtime}.json"
            env = dict(os.environ,PYTHONPATH=str(src.resolve()) if runtime in PINS else "",
                       TORCH_HOME=str(CACHE/"hub"),TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",
                       PYTORCH_ENABLE_MPS_FALLBACK="0",OMP_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1")
            proc = subprocess.run([sys.executable,"-B",__file__,"--worker",runtime,"--out",str(path)],
                                  env=env,capture_output=True,text=True)
            path.with_suffix(".log").write_text(proc.stderr)
            if proc.returncode:
                rows[runtime] = dict(error=proc.stderr.strip().splitlines()[-1][:180] if proc.stderr else str(proc.returncode))
            else:
                rows[runtime] = json.loads(path.read_text())
            print(i,runtime,rows[runtime].get("median_ms",rows[runtime].get("error")),flush=True)
        ref = np.load(dest/f"{i}-native.npy",allow_pickle=False)
        for runtime,row in rows.items():
            if "error" in row:
                continue
            y = np.load(dest/f"{i}-{runtime}.npy",allow_pickle=False)
            row["max_abs_error"] = float(np.max(np.abs(y-ref)))
            row["agreement"] = bool(np.allclose(y,ref,atol=1e-5,rtol=1e-5))
        report["rounds"].append(rows)
        (dest/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
