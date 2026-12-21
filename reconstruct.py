"""Convert an isolated object cutout or prepared RGB image into a vertex-colored GLB or PLY."""
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]="0"
import argparse
from pathlib import Path
from time import perf_counter

import torch
from metalport.runtime import session
from metalport.cubes import marching_cubes
from triposr import load_model, image_tensor, volume, RADIUS


def extract(net,planes,density,chunk):
    size=density.shape[0]
    v,f=marching_cubes(density,25.)
    if not len(f):
        raise ValueError("No surface at density 25. Try a different foreground or resolution.")
    xyz=v*(2./(size-1))-1.
    rgb=torch.cat([net.query(planes,part)[:,1:].sigmoid() for part in xyz.split(chunk)])
    return xyz*RADIUS,f,rgb


def as_mesh(tensors):
    import trimesh
    v,f,c=[a.cpu().numpy() for a in tensors]
    import numpy as np
    if not np.isfinite(v).all() or not np.isfinite(c).all() or f.min()<0 or f.max()>=len(v):
        raise ValueError("Invalid geometry or vertex colors")
    return trimesh.Trimesh(vertices=v,faces=f,vertex_colors=np.rint(c*255).astype(np.uint8),process=False)


def serialize(mesh,fmt):
    if fmt=="glb":
        # TripoSR z-up to glTF y-up, preserving handedness.
        mesh=mesh.copy()
        mesh.apply_transform([[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1]])
    return mesh.export(file_type=fmt)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--device",choices=("cpu","mps"),default="mps")
    parser.add_argument("--fast",action="store_true",help="M5 mixed precision")
    parser.add_argument("--resolution",type=int,default=256)
    parser.add_argument("--chunk",type=int,default=262144,help="approximate sample budget, minimum one XY-sized slab")
    args=parser.parse_args()
    if not 32<=args.resolution<=384 or args.chunk<1:
        parser.error("Expected resolution 32–384 and positive chunk")
    if args.fast and args.device!="mps":
        parser.error("Fast mode requires MPS")
    fmt=args.output.suffix[1:].lower()
    if fmt not in ("glb","ply") or args.output.exists() or not args.output.parent.is_dir():
        parser.error("Provide a new .glb or .ply path in an existing directory")
    if not args.source.is_file():
        parser.error("Missing input image")
    with session(args.device) as calls:
        image=image_tensor(args.source).to(args.device)
        net=load_model(args.device,"half" if args.fast else "fp32")
        if args.device=="mps":
            torch.mps.synchronize()
        t=perf_counter()
        planes=net(image)
        density=volume(net,planes,args.resolution,args.chunk,fused=args.fast)
        mesh=as_mesh(extract(net,planes,density,args.chunk))
        elapsed=perf_counter()-t
        data=serialize(mesh,fmt)
        with args.output.open("xb") as f:
            f.write(data)
        print(f"{args.output}  {len(mesh.vertices):,} vertices  {len(mesh.faces):,} faces  {elapsed:.3f}s including readback")
        print(dict(calls))

if __name__=="__main__":
    main()
