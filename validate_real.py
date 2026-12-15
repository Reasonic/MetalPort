"""Replay pinned, unmodified projects in fresh processes. Default to CPU, offline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
CACHE = ROOT/".cache/compat-real"
LOCK = json.loads((ROOT/"real.lock.json").read_text())
FLOW = ("pwc","liteflownet","unflow")
MODELS = (*FLOW,"sepconv","hed","nano")
EXPECTED = dict(pwc=("cost_volume/shifted",5), liteflownet=("cost_volume/shifted",5),
                unflow=("cost_volume/shifted",1), sepconv=("adaptive_separable/tiled",2),
                hed=("tensor.cuda",39), nano=("load",1))

# Run inside the isolated wheel process. Check real module boundaries even
# when a CLI reports the requested device or an adapter takes a different path.
MPS_PROBE = """
import collections, json, os, runpy, sys, torch
assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
assert torch.backends.mps.is_available()
seen = collections.Counter()
logits = []
def observe(module, inputs, output):
    if type(module).__name__ == "GPT" and not logits:
        assert output[0].device.type == "mps"
        logits.extend(output[0][0,-1].detach().float().cpu().tolist())
    if not isinstance(module, (torch.nn.Conv2d, torch.nn.ConvTranspose2d,
                               torch.nn.Linear, torch.nn.Embedding)):
        return
    x = inputs[0]
    devices = [t.device.type for t in (x, module.weight, output)]
    if devices != ["mps"] * 3:
        raise RuntimeError((type(module).__name__, devices))
    seen[type(module).__name__ + "/" + str(output.dtype)] += 1
path = sys.argv.pop(1)
handle = torch.nn.modules.module.register_module_forward_hook(observe)
try:
    runpy.run_module("metalport", run_name="__main__", alter_sys=True)
finally:
    handle.remove()
torch.mps.synchronize()
assert seen
with open(path, "x") as stream:
    json.dump(dict(mps_input_weight_output=dict(seen), implicit_fallback=False, first_logits=logits,
                   synchronized=True, live_driver_bytes=torch.mps.driver_allocated_memory()), stream)
"""

CPU_LOGITS = """
import json, runpy, sys, torch
path = sys.argv.pop(1)
sys.argv.pop(0)
first = []
def observe(module, inputs, output):
    if type(module).__name__ == "GPT" and not first:
        first.extend(output[0][0,-1].detach().float().cpu().tolist())
torch.nn.modules.module.register_module_forward_hook(observe)
runpy.run_path(sys.argv[0], run_name="__main__")
with open(path,"x") as stream:
    json.dump(first, stream)
"""


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def check(path, info):
    if path.stat().st_size != info["size"] or digest(path) != info["sha256"]:
        raise ValueError(f"Unverified file {path}")


def stage(target, download):
    for name, info in LOCK.items():
        src = CACHE/name
        if not src.exists() and download:
            src.parent.mkdir(exist_ok=True,parents=True)
            with tempfile.NamedTemporaryFile(dir=src.parent) as tmp:
                with urlopen(info["url"], timeout=180) as response:
                    shutil.copyfileobj(response, tmp)
                tmp.flush()
                check(Path(tmp.name),info)
                shutil.copyfile(tmp.name,src)
        if not src.exists():
            raise FileNotFoundError(f"Missing {name}. Review real.lock.json and use --fetch.")
        dest = target/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dest)
        check(dest,info)


def image(path):
    with Image.open(path) as im:
        return np.asarray(im,dtype=np.float32)


def flow_metrics(path,one,two):
    a,b = image(one),image(two)
    h,w,_ = a.shape
    data = path.read_bytes()
    assert struct.unpack("<4sii",data[:12]) == (b"PIEH",w,h)
    flow = np.frombuffer(data,offset=12,dtype="<f4").reshape(h,w,2)
    assert np.isfinite(flow).all()
    y,x = np.mgrid[:h,:w]
    sx,sy = x+flow[...,0],y+flow[...,1]
    valid = (sx>=0)&(sx<w-1)&(sy>=0)&(sy<h-1)
    assert valid.mean() > 0.75
    sx,sy = sx[valid],sy[valid]
    ix,iy = sx.astype(int),sy.astype(int)
    u,v = (sx-ix)[:,None],(sy-iy)[:,None]
    sampled = ((1-u)*b[iy,ix]+u*b[iy,ix+1])*(1-v) + ((1-u)*b[iy+1,ix]+u*b[iy+1,ix+1])*v
    before = float(np.abs(a[valid]-b[valid]).mean())
    after = float(np.abs(a[valid]-sampled).mean())
    assert after < before
    return dict(shape=list(flow.shape), valid_fraction=float(valid.mean()),
                rgb_mae_no_warp=before,rgb_mae_warped=after)


def outputs(model,images,dest,stdout,reference):
    if model in FLOW:
        prefix = "un-" if model=="unflow" else ""
        return flow_metrics(dest,images/(prefix+"one.png"),images/(prefix+"two.png"))
    if model == "sepconv":
        target = image(images/"frame10i11.png")
        def psnr(x):
            return float(10*np.log10(255**2/np.mean((target-x)**2)))
        pred = image(dest)
        assert pred.shape == target.shape
        actual = psnr(pred)
        avg = psnr((image(images/"frame10.png")+image(images/"frame11.png"))/2)
        assert np.isfinite(actual) and actual > avg
        return dict(psnr_db=actual,average_frames_psnr_db=avg,shape=list(pred.shape))
    if model == "hed":
        edge = image(dest)
        assert edge.shape == (320,480) and edge.std() > 1
        return dict(shape=list(edge.shape),pixel_std=float(edge.std()))
    def generated(text):
        return text.split("meta.pkl...\n",1)[1].rsplit("\n---------------",1)[0]
    sample = generated(stdout)
    assert sample.startswith("KING") and len(sample) == 104
    dest.write_text(sample)
    return dict(characters_generated=100,native_cpu_match=sample==generated(reference))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch",action="store_true",help="Download missing pinned files before execution")
    p.add_argument("--wheel",type=Path,required=True)
    p.add_argument("--previous",type=Path,help="Optionally reproduce the 0.11 CPU controls")
    p.add_argument("--device",choices=["cpu","mps"],default="cpu")
    p.add_argument("--placement",choices=["dynamic","source"],default="dynamic")
    p.add_argument("--tune-metal",action="store_true")
    p.add_argument("--out",type=Path,required=True,help="New directory for outputs and reports")
    p.add_argument("--models",nargs="+",choices=MODELS,default=MODELS)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True)
    summary = dict(device=args.device, placement=args.placement, tune_metal=args.tune_metal,
                   python=sys.version.split()[0], wheel_sha256=digest(args.wheel),
                   lock_sha256=digest(ROOT/"real.lock.json"),models={})
    if args.previous:
        summary["previous_sha256"] = digest(args.previous)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        stage(root,args.fetch)
        images = root/"images"
        for wheel,slot in ((args.wheel,"current"),(args.previous,"previous")):
            if wheel:
                with ZipFile(wheel) as z:
                    z.extractall(root/slot)
        env = dict(os.environ,TORCH_HOME=str(root/"hub"),PYTHONDONTWRITEBYTECODE="1",
                   TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",PYTORCH_ENABLE_MPS_FALLBACK="0",
                   OMP_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1",MKL_NUM_THREADS="1")
        def invoke(cwd,*cmd,slot="current",fail_ok=False):
            r = subprocess.run([sys.executable,"-B",*cmd],cwd=cwd,capture_output=True,text=True,
                               env=dict(env,PYTHONPATH=str(root/slot)))
            if r.returncode and not fail_ok:
                print(r.stderr[-2400:],file=sys.stderr)
                r.check_returncode()
            return r
        summary["torch"] = invoke(root,"-c","import torch;print(torch.__version__)").stdout.strip()
        for name in args.models:
            cwd = root/name
            print("Checking",name,flush=True)
            task = ["run.py"]
            reference = None
            if name=="nano":
                invoke(cwd,"data/shakespeare_char/prepare.py")
                task = ["sample.py","--seed=108","--num_samples=1","--max_new_tokens=100","--start=KING"]
                control = ["-c",CPU_LOGITS,root/"cpu-logits.json"] if args.device=="mps" else []
                reference = invoke(cwd,*control,*task,"--device=cpu").stdout
                dest = out/"nano.txt"
            else:
                dest = out/(name+(".flo" if name in FLOW else ".png"))
                if name=="hed":
                    task += ["--in",images/"sample.png"]
                else:
                    prefix = "un-" if name=="unflow" else ""
                    one,two = ("frame10","frame11") if name=="sepconv" else ("one","two")
                    task += ["--one",images/(prefix+one+".png"),"--two",images/(prefix+two+".png")]
                task += ["--out",dest]
            record = {}
            if args.previous:
                prior = task if name=="nano" else [*task[:-1],root/dest.name]
                old = invoke(cwd,"-m","metalport","run","--device","cpu",*prior,slot="previous",fail_ok=True)
                record["previous_cpu_exit"] = old.returncode
                if old.returncode:
                    record["previous_error"] = old.stderr.strip().splitlines()[-1].replace(str(root),".")
                elif name=="hed":
                    record["previous_output_sha256"] = digest(root/dest.name)
                elif name=="nano":
                    record["previous_cuda_amp_disabled"] = "Disabling" in old.stderr
            plan = json.loads(invoke(cwd,"-m","metalport","prepare",".","--json").stdout)
            record["review_items"] = [f for f in plan["findings"] if f["kind"]=="review"]
            report = out/(name+".json")
            flags = []
            if args.placement != "dynamic":
                flags.extend(["--placement",args.placement])
            if args.tune_metal:
                flags.append("--tune-metal")
            probe = out/(name+"-placement.json")
            entry = ["-c",MPS_PROBE,probe] if args.device == "mps" else ["-m","metalport"]
            r = invoke(cwd,*entry,"run","--device",args.device,*flags,"--report",report,*task)
            if args.device == "mps":
                record["placement_check"] = json.loads(probe.read_text())
                assert record["placement_check"]["live_driver_bytes"] > 0
                logits = record["placement_check"].pop("first_logits")
                if name=="nano":
                    cpu = np.array(json.loads((root/"cpu-logits.json").read_text()))
                    gpu = np.array(logits)
                    assert cpu.shape==gpu.shape and gpu.size and np.isfinite(gpu).all()
                    relative = float(np.linalg.norm(cpu-gpu)/np.linalg.norm(cpu))
                    record["first_logits"] = dict(relative_l2=relative, max_abs=float(np.abs(cpu-gpu).max()),
                                                   same_top_token=bool(cpu.argmax()==gpu.argmax()))
                    assert relative < 0.01 and cpu.argmax()==gpu.argmax()
            stats = json.loads(report.read_text())
            assert stats["device"] == args.device
            calls = record["calls"] = stats["calls"]
            key,n = EXPECTED[name]
            if args.tune_metal and name in (*FLOW,"sepconv"):
                assert calls.get(key,0)+calls.get(key.split("/")[0]+"/metal",0) == n
                assert stats["kernel_trials"]
            else:
                assert calls[key] == n
            if name=="nano":
                assert calls["autocast/"+args.device]==1 and "Disabling" not in r.stderr
            else:
                assert calls["hub_load"]==1
            record["checks"] = outputs(name,images,dest,r.stdout,reference)
            record["output_sha256"] = digest(dest)
            if args.device=="cpu" and "previous_output_sha256" in record:
                assert record["previous_output_sha256"] == record["output_sha256"]
            for file,info in LOCK.items():
                if file.endswith(".py"):
                    check(root/file,info)
            record["source_unchanged"] = True
            summary["models"][name] = record
            (out/"results.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
            print(record["checks"],flush=True)


if __name__ == "__main__":
    main()
