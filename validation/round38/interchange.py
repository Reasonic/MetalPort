"""Check explicit interchange separately from TensorRT engines."""
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
import onnx
import onnxruntime as ort
from safetensors import safe_open
import metalport

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/round38'


def main(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    inputs=torch.randn((47,384),generator=torch.Generator().manual_seed(108))
    src=ROOT/'.cache/ports/minilm/model.safetensors'
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    assert digest==json.loads((ROOT/'evidence/round22/results.json').read_bytes())['attention']['flash-minilm-source']['sha256'][src.name]
    with safe_open(src,framework='pt') as f:
        w=f.get_tensor('encoder.layer.0.attention.self.query.weight').float()
    graph=ROOT/'.cache/round38/projection.onnx'
    layer=torch.nn.Linear(384,384,bias=False)
    layer.weight=torch.nn.Parameter(w,requires_grad=False)
    torch.onnx.export(layer,inputs,graph,opset_version=17,dynamo=False,input_names=['hidden'])
    onnx.checker.check_model(str(graph))
    session=ort.InferenceSession(str(graph),providers=['CPUExecutionProvider'])
    ref=session.run(None,{'hidden':inputs.numpy()})[0]
    with metalport.enable('mps',root=HERE,placement=mode):
        import backend
        out=backend.projected(inputs,w)
        assert out.is_mps
        diff=out.cpu().numpy()-ref
        assert np.isfinite(diff).all() and abs(diff).max()<1e-4
    r=dict(mode=mode,sha256=digest,onnx=onnx.__version__,ort=ort.__version__,providers=ort.get_available_providers(),
           execution=session.get_providers(),max_abs=float(abs(diff).max()),device='mps',fallback='0')
    print(r)
    (OUT/('onnx-'+mode+'.json')).write_text(json.dumps(r))


if __name__=='__main__':
    main(sys.argv[1])
