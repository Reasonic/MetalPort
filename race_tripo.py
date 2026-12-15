"""Compare the same TripoSR workload on Metal and CUDA, using local inputs."""
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]="0"
import argparse
import base64
import hashlib
import json
import platform
import subprocess
import zlib
from pathlib import Path
import numpy as np
import torch
import transformers

from metalport import paired
from metalport.runtime import session
from metalport.triplane import silu_slabs,grid_slabs
from metalport.cubes import marching_cubes
from triposr import ROOT, DIGEST, weights, load_model, volume
from reconstruct import as_mesh, extract

INPUTS = {"horse":"ef397d61e123d8b6aed0be942d0f213497a5d1884c455b37cc20557dabe184c3",
          "hamburger":"2ca76db8ed2bbd3bb5d4a7e283005057866105010ffbe2504eb83c43f537dee9"}
SIZE, CHUNK = 256, 262144
MODES = {"direct_fp32":"fp32", "fused_mixed":"half"}
STAGES = ["encoder","density","mesh_color"]


def fingerprint():
    files = ["race_tripo.py","triposr.py","reconstruct.py"] + ["metalport/"+n for n in (
        "runtime.py","paired.py","attention.py","triplane.py","cubes.py","spatial.py",
        "triplane.metal","cubes.metal","geometry.cu","cuda_geometry.py")]
    h = hashlib.sha256()
    for name in files:
        h.update(name.encode())
        h.update((ROOT/name).read_bytes().replace(b"\r\n",b"\n"))
    return h.hexdigest()


def protocol():
    return dict(task="TripoSR-XYZ-1",source=fingerprint(),checkpoint=DIGEST,inputs=INPUTS,
                modes=MODES,stages=STAGES,batch=1,resolution=SIZE,chunk=CHUNK,threshold=25.,
                warmups=1,repeats=4,torch=torch.__version__.split("+")[0],
                transformers=transformers.__version__,tf32=False,automatic_cpu_fallback=False)


def fixture(name):
    with np.load(ROOT/f"fixtures/tripo/{name}.npz",allow_pickle=False) as f:
        a = f["image"]
    if (a.dtype != np.float32 or a.shape != (1,3,512,512)
            or hashlib.sha256(a.tobytes()).hexdigest()!=INPUTS[name]):
        raise ValueError(f"Fixture mismatch for {name}")
    return torch.from_numpy(a)


def configure(device):
    data = dict(backend=device,os=platform.platform(),python=platform.python_version(),
                torch=torch.__version__,transformers=transformers.__version__)
    if device=="cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA device visible. No benchmark was recorded.")
        import cupy as cp
        if torch.version.cuda is None or not torch.version.cuda.startswith("12."):
            raise RuntimeError("Use a CUDA 12 PyTorch build with cupy-cuda12x")
        if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")=="1":
            raise RuntimeError("Disable the TF32 environment override")
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
        props=torch.cuda.get_device_properties(0)
        data.update(gpu=props.name,capability=[props.major,props.minor],bytes=props.total_memory,
                    cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),cupy=cp.__version__,
                    driver=cp.cuda.runtime.driverGetVersion())
    else:
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable")
        data.update(gpu=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
                    bytes_recommended=torch.mps.recommended_max_memory())
    return data


def preflight(device):
    """Reject a broken kernel before the full workload. Include a partial thread block."""
    from scipy.spatial import cKDTree
    with session(device):
        axis=[torch.arange(s)-(s-1)/2 for s in (17,19,21)]
        d=5.25**2-sum(a*a for a in torch.meshgrid(*axis,indexing="ij"))
        ref,tri=marching_cubes(d,0.)
        v,f=marching_cubes(d.to(device),0.)
        v,f=v.cpu().numpy(),f.cpu().numpy()
        error,indices=cKDTree(ref.numpy()).query(v)
        canonical=lambda x:sorted(map(tuple,np.sort(x,axis=1)))
        if (len(v)!=len(ref) or error.max()>5e-5 or f.min()<0 or f.max()>=len(v)
                or canonical(indices[f])!=canonical(tri.numpy())):
            raise ValueError("Geometry self-test failed")
        t=torch.randn(3,13,13,11,generator=torch.Generator().manual_seed(73))
        expected=torch.nn.functional.silu(torch.cat(list(grid_slabs(t,400))).half().float()).half()
        actual=torch.cat(list(silu_slabs(t.to(device),400))).cpu()
        torch.testing.assert_close(actual,expected,atol=.002,rtol=.002)


def encode_array(a):
    return base64.b64encode(zlib.compress(a.tobytes(),6)).decode("ascii")


def unpack(text,length):
    stream=zlib.decompressobj()
    raw=stream.decompress(base64.b64decode(text,validate=True),length+1)
    if len(raw)!=length or not stream.eof or stream.unused_data:
        raise ValueError("Invalid comparison data")
    return np.frombuffer(raw,dtype=np.uint8)


def inspect(case, mode, output):
    field,geometry,net,planes=output
    mesh=as_mesh(geometry)
    if not mesh.is_volume or not mesh.is_watertight:
        raise ValueError(f"Invalid surface at {case}/{mode}")
    mask=np.packbits(field.cpu().numpy().reshape(-1)>=25.)
    # Compare colors at fixed positions to avoid depending on vertex order.
    axis=torch.linspace(-.75,.75,16)
    points=torch.stack(torch.meshgrid(axis,axis,axis,indexing="ij"),-1).reshape(-1,3).to(field.device)
    rgb=net.query(planes,points)[:,1:].sigmoid().cpu()
    if not rgb.isfinite().all():
        raise ValueError("Invalid RGB probes")
    return dict(mode=mode,vertices=len(mesh.vertices),faces=len(mesh.faces),components=int(mesh.body_count),
                occupancy=encode_array(mask),rgb=encode_array(rgb.numpy().astype("<f4")))


def check_pair(a,b):
    expected={"flash_attn_func/sdpa":32}
    if a["quality"]["mode"]=="fused_mixed":
        expected["triplane_project/separable"]=1
    if a["calls"]!=expected or b["calls"]!=expected:
        raise ValueError("Different or missing adapters")
    return quality(a["quality"],b["quality"])


def quality(x,y):
    m,n=[unpack(r["occupancy"],SIZE**3//8) for r in (x,y)]
    intersection=np.unpackbits(m&n).sum()
    union=np.unpackbits(m|n).sum()
    iou=float(intersection)/int(union) if union else 0.
    rgb=[unpack(r["rgb"],16**3*3*4).view("<f4") for r in (x,y)]
    mae=float(np.abs(rgb[0]-rgb[1]).mean())
    if not (iou>=.99 and mae<=.01):
        raise ValueError(f"Quality gate failed, IoU={iou}, color MAE={mae}")
    return dict(iou=iou,rgb_mae=mae,components=[x["components"],y["components"]],
                faces=[x["faces"],y["faces"]])


def run(device):
    host=configure(device)
    p=protocol()
    print(host,flush=True)
    preflight(device)
    state=weights()
    cases={k:fixture(k).to(device) for k in INPUTS}
    def build(mode):
        net=load_model(device,mode,state)
        use_fused=mode=="half"
        def trial(x,mark):
            planes=net(x)
            mark("encoder")
            density=volume(net,planes,SIZE,CHUNK,separable=use_fused,fused=use_fused)
            mark("density")
            geom=extract(net,planes,density,CHUNK)
            mark("mesh_color")
            if any(t.device!=x.device for t in (planes,density,*geom)):
                raise RuntimeError("Unexpected device transfer")
            return density,geom,net,planes
        return trial
    variants={name:build(mode) for name,mode in MODES.items()}
    rows=paired.measure(device,cases,variants,STAGES,inspect,warmups=p["warmups"],repeats=p["repeats"])
    within={}
    for case in cases:
        within[case]=quality(rows[case]["direct_fp32"]["quality"],rows[case]["fused_mixed"]["quality"])
        for key in variants:
            row=rows[case][key]
            check_pair(row,row)
    summary=paired.summarize(p,rows)
    print(json.dumps(summary,indent=2))
    return dict(host=host,protocol=p,rows=rows,median_ms=summary,within_device=within)


def compare(mps,cuda):
    if mps["host"]["backend"]!="mps" or cuda["host"]["backend"]!="cuda":
        raise ValueError("Expected MPS followed by CUDA")
    if mps["protocol"]!=protocol():
        raise ValueError("Use the same runner, PyTorch and Transformers versions as the MPS baseline")
    for report in (mps,cuda):
        if report["host"]["torch"].split("+")[0]!=protocol()["torch"]:
            raise ValueError("Inconsistent PyTorch metadata")
        for rows in report["rows"].values():
            for key,row in rows.items():
                if key!=row["quality"]["mode"]:
                    raise ValueError("Precision mode mismatch")
            quality(rows["direct_fp32"]["quality"],rows["fused_mixed"]["quality"])
    result=paired.compare(mps,cuda,check_pair)
    result["devices"]=[mps["host"]["gpu"],cuda["host"]["gpu"]]
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("mps","cuda","compare"))
    parser.add_argument("--mps",type=Path,default=ROOT/"evidence/paired_mps.json")
    parser.add_argument("--cuda",type=Path,default=ROOT/"evidence/paired_cuda.json")
    parser.add_argument("--report",type=Path,default=ROOT/"evidence/paired_comparison.json")
    args=parser.parse_args()
    path=getattr(args,args.action) if args.action!="compare" else args.report
    if path.exists():
        parser.error(f"{path} already exists. Choose a fresh output using --{args.action if args.action!='compare' else 'report'}")
    path.parent.mkdir(parents=True,exist_ok=True)
    if args.action=="compare":
        data=compare(json.loads(args.mps.read_text()),json.loads(args.cuda.read_text()))
        print(json.dumps(data,indent=2))
    else:
        data=run(args.action)
    payload=json.dumps(data,indent=2,allow_nan=False)
    with path.open("x") as f:
        f.write(payload+"\n")
    print("Saved",path)


if __name__=="__main__":
    main()
