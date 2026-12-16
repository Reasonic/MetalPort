"""Independent CPU decoding and a pinned upstream Marlin packing control."""
from pathlib import Path
import hashlib
import ast
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[2]
B=ROOT/'.cache/round35'
OUT=ROOT/'outputs/round35'
LOCK={'marlin.py':'1ede5735805b71b07f1f8be624812f912d02127ec7f7740fd2373f41a19377e6',
      'gptq.py':'5a6a483784adc7d9ee55e62f6dc4fdaf3a642f56796d2a6b8afea0b2364d751d',
      'awq.py':'a3ff4f116e01cfaa905440af4606c61089c788bf0dad7442314e0ad074843cf2',
      'gptq.safetensors':'44a35e86a46fe9735e3d8bc85a3c015a6d5d51dbf9917f907b18593dbe8bac3a',
      'awq.safetensors':'c50d807b7bed7ff314308972e0f4bcf4e5a70bc60ad88fc7df53940831ed0c1b',
      'config-AWQ.json':'bd20ae34a91eb38230b870d39f56677d1cda1e8b6688ad627e6efb6ca9f44090',
      'config-GPTQ-Int4.json':'91e75496c27fe4281b892ef56467a7153b1e7c285651081466ff1e3c8fa431a5'}


def verify(key):
    with (B/key).open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==LOCK[key]


def marlin():
    verify('marlin.py')
    env=dict(np=np,torch=torch,nn=nn)
    for node in ast.parse((B/'marlin.py').read_bytes()).body:
        if ((isinstance(node,ast.FunctionDef) and node.name=='_get_perms') or
            (isinstance(node,ast.Assign) and ast.unparse(node.value)=='_get_perms()') or
            (isinstance(node,ast.ClassDef) and node.name=='Layer')):
            exec(compile(ast.Module([node],[]),'reference','exec'),env)
    return env['Layer']


def control(state,name,fmt):
    def expand(a):
        return ((a.numpy().astype(np.uint32)[...,None]>>np.arange(0,32,4,dtype=np.uint32))&15).astype(np.float32)
    s=state[name+'.scales'].float().numpy()
    z=expand(state[name+'.qzeros'])
    w=expand(state[name+'.qweight'])
    if fmt=='gptq':
        matrix=w.transpose(0,2,1).reshape(-1,s.shape[1])
        zero=z.reshape(s.shape)+1
        idx=state[name+'.g_idx'].numpy()
    else:
        order=[0,4,1,5,2,6,3,7]
        matrix=w[:,:,order].reshape(-1,s.shape[1])
        zero=z[:,:,order].reshape(s.shape)
        idx=np.arange(len(matrix))//128
    return torch.from_numpy(((matrix-zero[idx])*s[idx]).T.copy())
