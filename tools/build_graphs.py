#!/usr/bin/env python3
"""Write the three ONNX graphs that run MatchAnything-ELoFTR in this plugin.

Usage:  python tools/build_graphs.py path/to/model.safetensors [output_dir]

The graphs describe only the *network*. They contain no weights: every weight is
an ONNX "external data" reference, i.e. a byte range inside the official
``model.safetensors`` published by the MatchAnything authors. The plugin ships
the graphs (about 200 KB) and downloads the weights once.

Why not simply use Hugging Face ``transformers``? It would pull in about 2 GB of
PyTorch, and its port of this model returns wrong matches (checked up to 5.27):
the two halves of its match table are indexed by different images, so pairs are
scrambled unless both images are already aligned, and the fine stage normalises
over the wrong axis. These graphs follow the authors' reference implementation.

    backbone.onnx   image[H,W] uint8            -> c [1,256,H/8,W/8], f4 [1,128,H/4,W/4], f2 [1,64,H/2,W/2]
    coarse.onnx     c of both images            -> matching 8x8 px cells, scores, attended features
    fine.onnx       attended c, f4, f2, cells   -> sub-pixel keypoints

H and W may be any multiple of 32 and may differ between the two images. Keypoint
(0, 0) is the outer corner of the top left pixel.
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np
from onnx import TensorProto, helper, numpy_helper

OPSET = 17  # understood by every ONNX Runtime from 1.12 on
IR_VERSION = 8
WEIGHTS = "model.safetensors"
FLOAT, UINT8, INT64 = TensorProto.FLOAT, TensorProto.UINT8, TensorProto.INT64

STAGE_BLOCKS = (1, 2, 4, 14)  # RepVGG blocks per backbone stage
STAGE_STRIDE = (2, 1, 2, 2)
DIM, HEADS, LAYERS = 256, 8, 4
TEMPERATURE = 0.1  # of the coarse dual softmax
BORDER = 2  # cells at the image border that never match
FINE_SPLIT = [56, 8]  # fine features used for pixel matching / sub-pixel regression


class Graph:
    """A small helper that makes writing ONNX nodes read like ordinary code."""

    def __init__(self, weights_path):
        with open(weights_path, "rb") as f:
            header_size = struct.unpack("<Q", f.read(8))[0]
            self.tensors = json.loads(f.read(header_size))
        self.data_start = 8 + header_size
        self.nodes, self.initializers, self.cache = [], {}, {}
        self.counter = 0

    def __call__(self, op, *inputs, outputs=1, **attributes):
        """Append a node; inputs are tensor names or constants. Returns its output name(s)."""
        self.counter += 1
        names = [f"{op}_{self.counter}_{i}" for i in range(outputs)]
        inputs = [x if isinstance(x, str) else self.constant(x) for x in inputs]
        self.nodes.append(helper.make_node(op, inputs, names, **attributes))
        return names[0] if outputs == 1 else names

    def constant(self, value):
        value = np.asarray(value)
        value = value.astype(np.float32 if value.dtype.kind == "f" else np.int64)
        key = (value.dtype.str, value.shape, value.tobytes())
        if key not in self.cache:
            name = self.cache[key] = f"const_{len(self.initializers)}"
            self.initializers[name] = numpy_helper.from_array(value, name)
        return self.cache[key]

    def weight(self, name):
        """Reference a tensor inside the safetensors file by offset and length."""
        if name not in self.initializers:
            start, end = self.tensors[name]["data_offsets"]
            tensor = TensorProto(
                name=name, data_type=FLOAT, dims=self.tensors[name]["shape"], data_location=TensorProto.EXTERNAL
            )
            for key, value in (("location", WEIGHTS), ("offset", self.data_start + start), ("length", end - start)):
                tensor.external_data.add(key=key, value=str(value))
            self.initializers[name] = tensor
        return name

    def size(self, x, axis):
        return self("Gather", self("Shape", x), axis)

    def shape(self, *dims):
        """A shape tensor from integers and scalar tensor names."""
        return self(
            "Concat", *[self("Unsqueeze", d, [0]) if isinstance(d, str) else np.array([d]) for d in dims], axis=0
        )

    def scan(self, state, sequence, body, n_state_out, n_scan_out):
        """Run `body(state, element) -> (state, *outputs)` over axis 0 of `sequence`."""
        outer, self.nodes = self.nodes, []
        self.counter += 1
        state_in, element = f"state_{self.counter}", f"element_{self.counter}"
        results = body(state_in, element)
        nodes, self.nodes = self.nodes, outer
        info = helper.make_empty_tensor_value_info
        graph = helper.make_graph(
            nodes, f"scan_{self.counter}", [info(state_in), info(element)], [info(r) for r in results]
        )
        return self("Scan", state, sequence, outputs=n_state_out + n_scan_out, body=graph, num_scan_inputs=1)

    def save(self, path, inputs, outputs):
        """`outputs` maps the public name to (internal name, type, shape)."""
        value = helper.make_tensor_value_info
        for name, (source, _, _) in outputs.items():
            self.nodes.append(helper.make_node("Identity", [source], [name]))
        graph = helper.make_graph(
            self.nodes,
            Path(path).stem,
            [value(n, t, s) for n, (t, s) in inputs.items()],
            [value(n, t, s) for n, (_, t, s) in outputs.items()],
            list(self.initializers.values()),
        )
        model = helper.make_model(
            graph,
            opset_imports=[helper.make_opsetid("", OPSET)],
            ir_version=IR_VERSION,
            producer_name="magic_georeferencer",
        )
        Path(path).write_bytes(model.SerializeToString(deterministic=True))


# --- backbone ----------------------------------------------------------------------------------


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
        eye = g("EyeLike", g("ConstantOfShape", [channels, channels]), dtype=FLOAT)
        kernel1 = g("Add", kernel1, g("Reshape", g("Mul", eye, scale0), [channels, channels, 1, 1]))
        bias = g("Add", bias, shift0)
    kernel = g("Add", kernel3, g("Pad", kernel1, [0, 0, 1, 1, 0, 0, 1, 1]))
    return g("Relu", g("Conv", x, kernel, bias, kernel_shape=[3, 3], pads=[1] * 4, strides=[stride] * 2))


def build_backbone(weights, path):
    g = Graph(weights)
    x = g("Unsqueeze", g("Div", g("Cast", "image", to=FLOAT), 255.0), [0, 1])
    stages = []
    for stage, blocks in enumerate(STAGE_BLOCKS):
        for block in range(blocks):
            stride = STAGE_STRIDE[stage] if block == 0 else 1
            x = repvgg_block(g, x, f"efficientloftr.backbone.stages.{stage}.blocks.{block}", stride)
        stages.append(x)
    g.save(
        path,
        {"image": (UINT8, ["h", "w"])},
        {
            "c": (stages[3], FLOAT, [1, 256, "h8", "w8"]),
            "f4": (stages[2], FLOAT, [1, 128, "h4", "w4"]),
            "f2": (stages[1], FLOAT, [1, 64, "h2", "w2"]),
        },
    )


# --- coarse matching ---------------------------------------------------------------------------


def tokens(g, x):
    """[1,C,h,w] -> [h*w,C]"""
    return g("Reshape", g("Transpose", x, perm=[0, 2, 3, 1]), [-1, DIM])


def linear(g, x, name):
    return g("MatMul", x, g("Transpose", g.weight(name), perm=[1, 0]))


def upsample(g, x, factor):
    return g(
        "Resize",
        x,
        "",
        np.array([1, 1, factor, factor], np.float32),
        mode="linear",
        coordinate_transformation_mode="half_pixel",
    )


def rotary_angles(g, h, w):
    """cos/sin [h*w,128,1] of the 2-D rotary position code.

    The authors stretch positions of images smaller than 832 px to the range seen in
    training. Without that, small and non-square images match better (measured on maps).
    """
    frequency = 1.0 / 10000.0 ** (np.arange(0, 128, 2) / 128.0)

    def angles(n, shape):
        position = g("Add", g("Cast", g("Range", 0, n, 1), to=FLOAT), 1.0)
        angle = g("Mul", g("Reshape", position, shape), frequency.reshape(1, 1, -1))
        return g("Unsqueeze", g("Expand", angle, g.shape(h, w, 64)), [3])

    angle = g("Reshape", g("Concat", angles(h, [-1, 1, 1]), angles(w, [1, -1, 1]), axis=3), [-1, 128, 1])
    return g("Cos", angle), g("Sin", angle)


def rotate(g, x, rotary):
    cos, sin = rotary
    pairs = g("Reshape", x, [-1, 128, 2])
    first, second = g("Split", pairs, [1, 1], outputs=2, axis=2)
    return g("Add", g("Mul", pairs, cos), g("Mul", g("Concat", g("Neg", second), first, axis=2), sin))


def attention(g, x, source, prefix, rotary=None):
    """One aggregated attention layer: tokens of 4x4 cells attend, the message is upsampled again."""
    pooled = g(
        "Conv",
        x,
        g.weight(prefix + ".aggregation.q_aggregation.weight"),
        kernel_shape=[4, 4],
        strides=[4, 4],
        group=DIM,
    )
    h, w = g.size(pooled, 2), g.size(pooled, 3)

    def norm(y, name):
        return g(
            "LayerNormalization",
            y,
            g.weight(f"{prefix}.{name}.weight"),
            g.weight(f"{prefix}.{name}.bias"),
            axis=-1,
            epsilon=1e-5,
        )

    def split_heads(y, perm):
        return g("Transpose", g("Reshape", y, [-1, HEADS, DIM // HEADS]), perm=perm)

    query = norm(tokens(g, pooled), "aggregation.norm")
    context = norm(tokens(g, g("MaxPool", source, kernel_shape=[4, 4], strides=[4, 4])), "aggregation.norm")
    q = linear(g, query, prefix + ".attention.q_proj.weight")
    k = linear(g, context, prefix + ".attention.k_proj.weight")
    v = linear(g, context, prefix + ".attention.v_proj.weight")
    if rotary:
        q, k = rotate(g, q, rotary), rotate(g, k, rotary)
    similarity = g("MatMul", split_heads(q, [1, 0, 2]), split_heads(k, [1, 2, 0]))
    weights = g("Softmax", g("Mul", similarity, (DIM // HEADS) ** -0.5), axis=-1)
    message = g("Transpose", g("MatMul", weights, split_heads(v, [1, 0, 2])), perm=[1, 0, 2])
    message = linear(g, g("Reshape", message, [-1, DIM]), prefix + ".attention.o_proj.weight")
    message = upsample(g, g("Reshape", g("Transpose", message, perm=[1, 0]), g.shape(1, DIM, h, w)), 4)

    y = g("Transpose", g("Concat", x, message, axis=1), perm=[0, 2, 3, 1])
    y = g("LeakyRelu", linear(g, y, prefix + ".mlp.fc1.weight"), alpha=0.01)
    y = norm(linear(g, y, prefix + ".mlp.fc2.weight"), "mlp.layer_norm")
    return g("Add", x, g("Transpose", y, perm=[0, 3, 1, 2]))


def mutual_matches(g, c0, c1):
    """Dual-softmax confidence and mutual nearest neighbours between all cells of both images.

    The full similarity matrix has (H*W/64)^2 entries, half a gigabyte at 832 px. It is
    therefore never stored: two scans visit it one row of cells at a time. The first
    collects the softmax denominators, the second the best match per row and column.
    """
    n1 = g("Mul", g.size(c1, 2), g.size(c1, 3))
    rows = g("Reshape", tokens(g, c0), g.shape(g.size(c0, 2), g.size(c0, 3), DIM))
    columns = g("Transpose", g("Mul", tokens(g, c1), 1.0 / (DIM * TEMPERATURE)), perm=[1, 0])
    lowest = g("Expand", -1e30, g.shape(n1))

    def log_sum_exp(x, axis):
        peak = g("ReduceMax", x, axes=[axis], keepdims=1)
        total = g("ReduceSum", g("Exp", g("Sub", x, peak)), [axis], keepdims=1)
        return g("Squeeze", g("Add", peak, g("Log", total)), [axis])

    def denominators(column_lse, row):
        similarity = g("MatMul", row, columns)
        peaks = g("Concat", g("Unsqueeze", column_lse, [0]), g("Unsqueeze", log_sum_exp(similarity, 0), [0]), axis=0)
        return log_sum_exp(peaks, 0), g("Unsqueeze", log_sum_exp(similarity, 1), [1])

    column_lse, row_lse = g.scan(lowest, rows, denominators, 1, 1)
    column_half = g("Mul", column_lse, 0.5)
    rows_and_lse = g("Concat", rows, g("Mul", row_lse, 0.5), axis=2)

    def best(column_best, row):
        features, row_half = g("Split", row, [DIM, 1], outputs=2, axis=1)
        half_log = g("Sub", g("Sub", g("MatMul", features, columns), row_half), column_half)
        return (
            g("Max", column_best, g("ReduceMax", half_log, axes=[0], keepdims=0)),
            g("ReduceMax", half_log, axes=[1], keepdims=0),
            g("ArgMax", half_log, axis=1, keepdims=0),
        )

    column_best, row_best, partner = g.scan(lowest, rows_and_lse, best, 1, 2)
    row_best, partner = g("Reshape", row_best, [-1]), g("Reshape", partner, [-1])
    mutual = g("Equal", row_best, g("Gather", column_best, partner))
    return mutual, g("Exp", g("Mul", row_best, 2.0)), partner


def interior(g, c):
    """Mask [h*w] of the cells that are not at the image border."""

    def along(axis, shape):
        n = g.size(c, axis)
        i = g("Range", 0, n, 1)
        return g("Reshape", g("And", g("GreaterOrEqual", i, BORDER), g("Less", i, g("Sub", n, BORDER))), shape)

    return g("Reshape", g("And", along(2, [-1, 1]), along(3, [1, -1])), [-1])


def build_coarse(weights, path):
    g = Graph(weights)
    c0, c1 = "c0", "c1"
    rotary0, rotary1 = (rotary_angles(g, g("Div", g.size(c, 2), 4), g("Div", g.size(c, 3), 4)) for c in (c0, c1))
    for layer in range(LAYERS):
        prefix = f"efficientloftr.local_feature_transformer.layers.{layer}"
        c0 = attention(g, c0, c0, prefix + ".self_attention", rotary0)
        c1 = attention(g, c1, c1, prefix + ".self_attention", rotary1)
        c0 = attention(g, c0, c1, prefix + ".cross_attention")
        c1 = attention(g, c1, c0, prefix + ".cross_attention")  # sees the updated c0, as in training

    mutual, score, partner = mutual_matches(g, c0, c1)
    valid = g("And", mutual, g("And", interior(g, c0), g("Gather", interior(g, c1), partner)))
    valid = g("And", valid, g("Greater", score, "min_score"))
    # Keep the best match of every 2x2 block of cells: plenty of matches, evenly spread.
    score = g("Reshape", g("Where", valid, score, 0.0), g.shape(1, 1, g.size(c0, 2), g.size(c0, 3)))
    score, cell = g("MaxPool", score, outputs=2, kernel_shape=[2, 2], strides=[2, 2])
    score = g("Reshape", score, [-1])
    kept = g("Reshape", g("NonZero", g("Greater", score, 0.0)), [-1])
    cell0 = g("Gather", g("Reshape", cell, [-1]), kept)
    g.save(
        path,
        {"c0": (FLOAT, [1, 256, "h0", "w0"]), "c1": (FLOAT, [1, 256, "h1", "w1"]), "min_score": (FLOAT, [])},
        {
            "cells0": (cell0, INT64, ["n"]),
            "cells1": (g("Gather", partner, cell0), INT64, ["n"]),
            "scores": (g("Gather", score, kept), FLOAT, ["n"]),
            "attended0": (c0, FLOAT, [1, 256, "h0", "w0"]),
            "attended1": (c1, FLOAT, [1, 256, "h1", "w1"]),
        },
    )


# --- fine matching -----------------------------------------------------------------------------


def upsampling_kernels():
    """Matrices that turn a 6x6 patch at half resolution into the full-resolution windows of the model.

    The original upsamples whole feature maps and cuts out an 8x8 window per cell in the
    first image and a 10x10 window in the second one. Interpolating just the windows gives
    identical values with a quarter of the memory.
    """
    kernel = np.zeros((10, 6))
    for row, pixel in enumerate(range(-1, 9)):
        position = (pixel + 0.5) / 2 - 0.5
        low = int(np.floor(position))
        kernel[row, low + 1] += 1 - (position - low)
        kernel[row, low + 2] += position - low
    return np.kron(kernel[1:9], kernel[1:9]), np.kron(kernel, kernel)


def fine_features(g, c, f4, f2):
    """Fuse the attended coarse features with the backbone's -> [64, H/2*W/2]."""

    def conv(x, name, size):
        return g("Conv", x, g.weight(f"refinement_layer.{name}.weight"), kernel_shape=[size] * 2, pads=[size // 2] * 4)

    x = upsample(g, conv(g("Mul", c, DIM**-0.5), "out_conv", 1), 2)
    for i, skip in enumerate((f4, f2)):
        layer = f"out_conv_layers.{i}"
        x = conv(g("Add", conv(skip, layer + ".out_conv1", 1), x), layer + ".out_conv2", 3)
        stats = [
            g.weight(f"refinement_layer.{layer}.batch_norm.{n}")
            for n in ("weight", "bias", "running_mean", "running_var")
        ]
        x = conv(g("LeakyRelu", g("BatchNormalization", x, *stats, epsilon=1e-5), alpha=0.01), layer + ".out_conv3", 3)
        if i == 0:
            x = upsample(g, x, 2)
    return g("Reshape", x, [64, -1])


def windows(g, features, cell, cells_per_row, kernel):
    """Full-resolution feature windows [n, window, 64] around each matched cell."""
    rows, columns = np.meshgrid(np.arange(-1, 5), np.arange(-1, 5), indexing="ij")
    top = g("Mul", g("Reshape", g("Div", cell, cells_per_row), [-1, 1]), 4)
    left = g("Mul", g("Reshape", g("Mod", cell, cells_per_row), [-1, 1]), 4)
    index = g(
        "Add",
        g("Mul", g("Add", top, rows.reshape(1, -1)), g("Mul", cells_per_row, 4)),
        g("Add", left, columns.reshape(1, -1)),
    )
    patches = g("Gather", features, index, axis=1)  # [64, n, 36]
    return g("MatMul", kernel, g("Transpose", patches, perm=[1, 2, 0]))


def build_fine(weights, path):
    g = Graph(weights)
    width0, width1 = g.size("attended0", 3), g.size("attended1", 3)
    kernel0, kernel1 = upsampling_kernels()
    window0 = windows(g, fine_features(g, "attended0", "f4_0", "f2_0"), "cells0", width0, kernel0)
    window1 = windows(g, fine_features(g, "attended1", "f4_1", "f2_1"), "cells1", width1, kernel1)
    match0, regress0 = g("Split", window0, FINE_SPLIT, outputs=2, axis=2)
    match1, regress1 = g("Split", window1, FINE_SPLIT, outputs=2, axis=2)

    # Stage 1: the best pixel pair of the two windows, again by dual softmax.
    similarity = g("MatMul", match0, g("Transpose", g("Div", match1, 64.0), perm=[0, 2, 1]))
    confidence = g("Mul", g("Softmax", similarity, axis=1), g("Softmax", similarity, axis=2))
    inner = np.array([r * 10 + c for r in range(1, 9) for c in range(1, 9)])
    best = g("ArgMax", g("Reshape", g("Gather", confidence, inner, axis=2), [-1, 64 * 64]), axis=1, keepdims=0)
    pixel0, pixel1 = g("Div", best, 64), g("Mod", best, 64)

    # Stage 2: sub-pixel offset, the expectation over a 3x3 neighbourhood. The network was
    # trained with these neighbours addressed one row and column too low (and wrapping
    # around at -1), so inference has to do the same.
    dy, dx = (d.reshape(1, 9) for d in np.meshgrid([-1, 0, 1], [-1, 0, 1], indexing="ij"))
    row = g("Mod", g("Add", g("Reshape", g("Div", pixel1, 8), [-1, 1]), dy + 10), 10)
    column = g("Mod", g("Add", g("Reshape", g("Mod", pixel1, 8), [-1, 1]), dx + 10), 10)
    n = g.size(best, 0)
    neighbours = g(
        "GatherElements",
        regress1,
        g("Expand", g("Unsqueeze", g("Add", g("Mul", row, 10), column), [2]), g.shape(n, 9, 8)),
        axis=1,
    )
    centre = g("GatherElements", regress0, g("Expand", g("Reshape", pixel0, [-1, 1, 1]), g.shape(n, 1, 8)), axis=1)
    heat = g("MatMul", neighbours, g("Transpose", centre, perm=[0, 2, 1]))
    heat = g("Softmax", g("Mul", heat, 1 / (np.sqrt(8.0) * 10.0)), axis=1)
    offset = g("ReduceSum", g("Mul", heat, np.stack([dx[0], dy[0]], 1)[None].astype(np.float32)), [1], keepdims=0)

    def keypoints(cell, cells_per_row, pixel):
        def xy(index, width):
            return g(
                "Concat",
                g("Reshape", g("Mod", index, width), [-1, 1]),
                g("Reshape", g("Div", index, width), [-1, 1]),
                axis=1,
            )

        return g("Sub", g("Cast", g("Add", g("Mul", xy(cell, cells_per_row), 8), xy(pixel, 8)), to=FLOAT), 3.5)

    features = {
        f"{name}_{i}" if name != "attended" else f"attended{i}": (FLOAT, [1, c, f"h{i}_{s}", f"w{i}_{s}"])
        for i in (0, 1)
        for name, c, s in (("attended", 256, 8), ("f4", 128, 4), ("f2", 64, 2))
    }
    g.save(
        path,
        {**features, "cells0": (INT64, ["n"]), "cells1": (INT64, ["n"])},
        {
            "keypoints0": (keypoints("cells0", width0, pixel0), FLOAT, ["n", 2]),
            "keypoints1": (g("Add", keypoints("cells1", width1, pixel1), offset), FLOAT, ["n", 2]),
        },
    )


def main(weights, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, build in (("backbone", build_backbone), ("coarse", build_coarse), ("fine", build_fine)):
        path = output_dir / f"{name}.onnx"
        build(weights, path)
        print(f"{path}  {path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main(
        sys.argv[1],
        sys.argv[2] if len(sys.argv) > 2 else Path(__file__).parents[1] / "magic_georeferencer" / "matchanything",
    )
