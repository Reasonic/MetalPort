"""Pinned projection and a source-available scratch-using FP32 plugin."""

import base64
import hashlib
import json
from pathlib import Path

import numpy as np

SPEC = json.loads(Path("evidence/field/local30/engine.json").read_text())
MODEL = base64.b64decode(SPEC["model_base64"])
assert hashlib.sha256(MODEL).hexdigest() == SPEC["sha256"]
CODE = """extern "C" __global__ void shift(const float *x,float *workspace,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) workspace[i]=x[i]+1.f;
}
extern "C" __global__ void square(const float *workspace,float *y,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) y[i]=workspace[i]*workspace[i];
}"""
PLUGIN = dict(
    name="ShiftSquare",
    namespace="metalport",
    version="1",
    source=hashlib.sha256(CODE.encode()).hexdigest(),
    workspace="one float32 per element",
)


def array(row):
    return (
        np.frombuffer(base64.b64decode(row["bytes"]), dtype=row["dtype"])
        .reshape(row["shape"])
        .copy()
    )


def samples():
    for row in SPEC["cases"]:
        yield array(row["inputs"]["features"]), array(row["outputs"]["scores"])


def encode(y):
    return dict(
        shape=list(y.shape),
        dtype=y.dtype.str,
        bytes=base64.b64encode(y.tobytes()).decode(),
    )
