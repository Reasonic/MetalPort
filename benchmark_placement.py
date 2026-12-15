"""Interleaved CPU placement benchmarks with a pinned 0.12 control and nanoGPT."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
from types import ModuleType
from zipfile import ZipFile

import torch
import metalport
from metalport.compat import transform
from metalport.placement import place

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache/compat-real"
CONTROL = "e9617b76db5feb2466471e11e6cb5a0559ee7db57096afd67b253c3fef650022"


def verified(path, sha):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
            raise ValueError(f"Unexpected file {path}")
    return path


def load_models():
    lock = json.loads((ROOT / "real.lock.json").read_text())
    def asset(name):
        return verified(CACHE/name,lock[name]["sha256"])
    checkpoint = torch.load(asset("nano/out/ckpt.pt"),map_location="cpu",weights_only=True)
    source = asset("nano/model.py")
    weights = {k.removeprefix("_orig_mod."):v for k,v in checkpoint["model"].items()}
    nets = []
    for name in ("native","source"):
        m = ModuleType("bench_"+name)
        sys.modules[m.__name__] = m
        code = (compile(source.read_bytes(),str(source),"exec") if name=="native"
                else transform(source,placement="source")[0])
        exec(code,m.__dict__)
        net = m.GPT(m.GPTConfig(**checkpoint["model_args"])).eval()
        net.load_state_dict(weights,assign=True)
        nets.append(net)
    return nets


def compare(native, source, control, x, rounds, loops):
    values = {name:[] for name in ("native","previous","dynamic","source")}
    contexts = dict(native=nullcontext, previous=lambda:control.Compatibility("cpu",None),
                    dynamic=lambda:metalport.enable("cpu"),
                    source=lambda:metalport.enable("cpu",root=CACHE/"nano",placement="source"))
    def measure(name, count):
        net = source if name=="source" else native
        def forward():
            if name=="source":
                return net(place(x.to,"cuda"))[0]
            return net(x.to("cpu" if name=="native" else "cuda"))[0]
        with contexts[name]() as session:
            start = time.perf_counter_ns()
            for _ in range(count):
                out = forward()
            duration = (time.perf_counter_ns()-start)/1e6/count
            if session is not None:
                assert session.counts["to"] == count
        return out,duration
    order = list(values)
    with torch.inference_mode():
        ref = measure("native",1)[0]
        for name in order:
            torch.testing.assert_close(measure(name,4)[0],ref,atol=0,rtol=0)
        for r in range(rounds):
            offset = r % 4
            names = order[offset:]+order[:offset]
            for name in (names if (r//4)%2==0 else reversed(names)):
                y,ms = measure(name,loops)
                assert torch.equal(y,ref)
                values[name].append(ms)
    medians = {name:statistics.median(seq) for name,seq in values.items()}
    return dict(raw_ms=values,median_ms=medians,loops=loops,exact=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--rounds",type=int,default=32)
    args=p.parse_args()
    if args.rounds < 8 or args.rounds%8:
        p.error("use a positive multiple of eight rounds")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    legacy=ModuleType("metalport._control")
    with ZipFile(verified(ROOT/"dist/metalport-0.12.0-py3-none-any.whl",CONTROL)) as z:
        exec(compile(z.read("metalport/placement.py"),"0.12/placement.py","exec"),legacy.__dict__)
    nets=load_models()
    generator=torch.Generator().manual_seed(108)
    results=dict(torch=torch.__version__,python=sys.version.split()[0],device="cpu",
                 threads=1,control=CONTROL,rounds=args.rounds,tests={})
    for length,loops in [(1,8),(128,2),(256,1)]:
        x=torch.randint(0,65,(1,length),generator=generator)
        row=compare(*nets,legacy,x,args.rounds,loops)
        results["tests"][str(length)]=row
        print(length,row["median_ms"],flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x") as file:
        json.dump(results,file,indent=2,allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
