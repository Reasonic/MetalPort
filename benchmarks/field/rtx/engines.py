"""Build locally trusted engines, deserialize them and collect the runtime contract."""

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
import tensorrt as trt
import onnx
from project import CODE, MODEL, SPEC, PLUGIN, samples, encode

LOG = trt.Logger(trt.Logger.ERROR)
calls = []
owners = []
kernels = []


class ShiftSquare(trt.IPluginV2DynamicExt):
    def __init__(self):
        super().__init__()
        self.num_outputs = 1
        self.plugin_type = PLUGIN["name"]
        self.plugin_version = PLUGIN["version"]
        self.plugin_namespace = PLUGIN["namespace"]
        owners.append(self)

    def clone(self):
        return ShiftSquare()

    def initialize(self):
        return 0

    def terminate(self):
        pass

    def configure_plugin(self, inputs, outputs):
        pass

    def get_output_datatype(self, index, types):
        return types[0]

    def get_output_dimensions(self, index, inputs, builder):
        return inputs[0]

    def supports_format_combination(self, pos, desc, n):
        return (
            desc[pos].type == trt.float32
            and desc[pos].format == trt.TensorFormat.LINEAR
        )

    def get_workspace_size(self, inputs, outputs):
        return int(np.prod(tuple(inputs[0].dims))) * 4

    def serialize(self):
        return b"SS1"

    def destroy(self):
        pass

    def enqueue(self, ins, outs, inputs, outputs, workspace, stream):
        import cupy as cp

        n = int(np.prod(tuple(ins[0].dims)))
        assert workspace and n > 0
        if not kernels:
            for name in ("shift", "square"):
                kernels.append(cp.RawKernel(CODE, name))
        with cp.cuda.ExternalStream(stream):
            for f, x, y in zip(
                kernels, [inputs[0], workspace], [workspace, outputs[0]]
            ):
                f(((n + 31) // 32,), (32,), (np.uint64(x), np.uint64(y), np.int32(n)))
        calls.append(n * 4)


class Creator(trt.IPluginCreator):
    def __init__(self):
        super().__init__()
        self.name = PLUGIN["name"]
        self.plugin_version = PLUGIN["version"]
        self.plugin_namespace = PLUGIN["namespace"]
        self.field_names = trt.PluginFieldCollection([])

    def deserialize_plugin(self, name, data):
        assert bytes(data) == b"SS1"
        return ShiftSquare()

    def create_plugin(self, name, fields):
        return ShiftSquare()


def run(kind, root):
    dynamic = kind != "static"
    plugin = kind == "plugin"
    builder = trt.Builder(LOG)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, LOG)
    model = onnx.load_from_string(MODEL)
    if not dynamic:
        for val in (model.graph.input[0], model.graph.output[0]):
            val.type.tensor_type.shape.dim[0].dim_value = 4
    source = model.SerializeToString()
    assert parser.parse(source), [
        str(parser.get_error(i)) for i in range(parser.num_errors)
    ]
    if plugin:
        before = network.get_output(0)
        network.unmark_output(before)
        before.name = "pre_plugin"
        layer = network.add_plugin_v2([before], ShiftSquare())
        layer.name = "source_shift_square"
        final = layer.get_output(0)
        final.name = "scores"
        network.mark_output(final)
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 128 << 20)
    if dynamic:
        profile = builder.create_optimization_profile()
        profile.set_shape("features", (1, 3), (4, 3), (9, 3))
        assert bool(profile) and config.add_optimization_profile(profile) == 0
    data = builder.build_serialized_network(network, config)
    assert data is not None
    path = root / (kind + ".plan")
    path.write_bytes(bytes(data))
    runtime = trt.Runtime(LOG)
    engine = runtime.deserialize_cuda_engine(path.read_bytes())
    assert engine
    context = engine.create_execution_context()
    inspector = engine.create_engine_inspector()
    bindings = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        bindings[name] = dict(
            shape=list(engine.get_tensor_shape(name)),
            mode=str(engine.get_tensor_mode(name)),
            dtype=str(engine.get_tensor_dtype(name)),
        )
    stream = torch.cuda.current_stream()
    cases = []
    for a, expected in samples():
        n = len(a)
        if not dynamic and n != 4:
            continue
        if dynamic:
            assert context.set_input_shape("features", a.shape)
        x = torch.from_numpy(a).cuda()
        y = torch.empty(tuple(context.get_tensor_shape("scores")), device="cuda")
        for name, t in [("features", x), ("scores", y)]:
            assert context.set_tensor_address(name, t.data_ptr())
        calls.clear()
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        got = y.cpu().numpy()
        if plugin:
            expected = (expected + 1) ** 2
            assert calls == [expected.nbytes], calls
        np.testing.assert_array_equal(got, expected)
        cases.append(dict(n=n, output=encode(got), workspace=list(calls)))
    inspector.execution_context = context
    layers = [
        json.loads(inspector.get_layer_information(i, trt.LayerInformationFormat.JSON))
        for i in range(engine.num_layers)
    ]
    rejected = []
    for n in [0, 10] if dynamic else [1, 9]:
        if not context.set_input_shape("features", (n, 3)):
            rejected.append(n)
        else:
            raise AssertionError(("unexpected shape", n))
    return dict(
        sha256=hashlib.sha256(bytes(data)).hexdigest(),
        size=len(bytes(data)),
        source=hashlib.sha256(source).hexdigest(),
        bindings=bindings,
        profile=[list(x) for x in engine.get_tensor_profile_shape("features", 0)]
        if dynamic
        else [],
        layers=layers,
        cases=cases,
        rejected=rejected,
        plugin=PLUGIN if plugin else None,
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    cu = torch.cuda
    cu.init()
    print(cu.get_device_name(), trt.__version__, flush=True)
    creator = Creator()
    assert trt.get_plugin_registry().register_creator(creator, PLUGIN["namespace"])
    for kind in sys.argv[2:]:
        item = run(kind, root)
        item.update(
            tensorrt=trt.__version__,
            torch=torch.__version__,
            device=cu.get_device_name(),
            cuda=torch.version.cuda,
            fixture=SPEC["sha256"],
        )
        (root / (kind + ".json")).write_text(json.dumps(item, indent=2) + "\n")
        print(kind, item["sha256"], item["rejected"], flush=True)
