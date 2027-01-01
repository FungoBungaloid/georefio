#!/usr/bin/env python3
"""Write the ONNX graph of the network that the plugin uses.

Usage, with the package onnx:  python tools/build_graph.py path/to/model.safetensors [output]

The network is the first stage of MatchAnything-ELoFTR, a RepVGG backbone. The graph contains no weights: each of them
is an ONNX "external data" reference, i.e. a byte range inside the official ``model.safetensors`` published by the
authors. The plugin ships the graph, and downloads the weights once.

    image [height, width] uint8  ->  cells [1, 256, height / 8, width / 8]

Height and width may be any multiple of 8.
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np
from onnx import TensorProto, helper, numpy_helper

OPSET = 18  # understood by every ONNX Runtime from 1.14 on
IR_VERSION = 8
WEIGHTS = "model.safetensors"
BLOCKS = (1, 2, 4, 14)  # in each stage of the backbone
STRIDES = (2, 1, 2, 2)  # of the first one of them


class Graph:
    """Makes writing ONNX nodes read like ordinary code."""

    def __init__(self, weights: Path):
        with open(weights, "rb") as file:
            header_size = struct.unpack("<Q", file.read(8))[0]
            self.tensors = json.loads(file.read(header_size))
        self.data_start = 8 + header_size
        self.nodes, self.initializers = [], {}

    def __call__(self, op, *inputs, **attributes):
        """Append a node. Inputs are names of tensors, or constants. Returns the name of the output."""
        name = f"{op}_{len(self.nodes)}"
        inputs = [value if isinstance(value, str) else self.constant(value) for value in inputs]
        self.nodes.append(helper.make_node(op, inputs, [name], **attributes))
        return name

    def constant(self, value):
        value = np.asarray(value)
        value = value.astype(np.float32 if value.dtype.kind == "f" else np.int64)
        name = f"constant_{value.dtype}_{value.ravel().tolist()}".replace(" ", "")
        self.initializers[name] = numpy_helper.from_array(value, name)
        return name

    def weight(self, name):
        """Reference a tensor inside the safetensors file by offset and length."""
        start, end = self.tensors[name]["data_offsets"]
        tensor = TensorProto(
            name=name, data_type=TensorProto.FLOAT, dims=self.tensors[name]["shape"], data_location=TensorProto.EXTERNAL
        )
        for key, value in (("location", WEIGHTS), ("offset", self.data_start + start), ("length", end - start)):
            tensor.external_data.add(key=key, value=str(value))
        self.initializers[name] = tensor
        return name

    def save(self, path: Path, image: str, cells: str):
        self.nodes.append(helper.make_node("Identity", [cells], ["cells"]))
        graph = helper.make_graph(
            self.nodes,
            path.stem,
            [helper.make_tensor_value_info(image, TensorProto.UINT8, ["height", "width"])],
            [helper.make_tensor_value_info("cells", TensorProto.FLOAT, [1, 256, "rows", "columns"])],
            list(self.initializers.values()),
        )
        model = helper.make_model(
            graph,
            opset_imports=[helper.make_opsetid("", OPSET)],
            ir_version=IR_VERSION,
            producer_name="magic_georeferencer",
        )
        path.write_bytes(model.SerializeToString(deterministic=True))


def norm_as_scale_and_shift(g, prefix):
    scale = g("Div", g.weight(prefix + ".weight"), g("Sqrt", g("Add", g.weight(prefix + ".running_var"), 1e-5)))
    return scale, g("Sub", g.weight(prefix + ".bias"), g("Mul", g.weight(prefix + ".running_mean"), scale))


def repvgg_block(g, x, prefix, stride):
    """Merge the 3x3, 1x1 and identity branches into a single 3x3 convolution.

    The merge only involves weights, so ONNX Runtime evaluates it once at load time.
    """
    scale3, shift3 = norm_as_scale_and_shift(g, prefix + ".conv1.norm")
    scale1, shift1 = norm_as_scale_and_shift(g, prefix + ".conv2.norm")
    kernel3 = g("Mul", g.weight(prefix + ".conv1.conv.weight"), g("Reshape", scale3, [-1, 1, 1, 1]))
    kernel1 = g("Mul", g.weight(prefix + ".conv2.conv.weight"), g("Reshape", scale1, [-1, 1, 1, 1]))
    bias = g("Add", shift3, shift1)
    if prefix + ".identity.weight" in g.tensors:
        channels = g.tensors[prefix + ".identity.weight"]["shape"][0]
        scale0, shift0 = norm_as_scale_and_shift(g, prefix + ".identity")
        eye = g("EyeLike", g("ConstantOfShape", [channels, channels]), dtype=TensorProto.FLOAT)
        kernel1 = g("Add", kernel1, g("Reshape", g("Mul", eye, scale0), [channels, channels, 1, 1]))
        bias = g("Add", bias, shift0)
    kernel = g("Add", kernel3, g("Pad", kernel1, [0, 0, 1, 1, 0, 0, 1, 1]))
    return g("Relu", g("Conv", x, kernel, bias, kernel_shape=[3, 3], pads=[1] * 4, strides=[stride] * 2))


def main(weights, output=Path(__file__).parents[1] / "magic_georeferencer" / "core" / "network.onnx"):
    g = Graph(weights)
    x = g("Unsqueeze", g("Div", g("Cast", "image", to=TensorProto.FLOAT), 255.0), [0, 1])
    for stage, (blocks, stride) in enumerate(zip(BLOCKS, STRIDES)):
        for block in range(blocks):
            prefix = f"efficientloftr.backbone.stages.{stage}.blocks.{block}"
            x = repvgg_block(g, x, prefix, 1 if block else stride)
    g.save(Path(output), "image", x)


if __name__ == "__main__":
    main(*sys.argv[1:])
