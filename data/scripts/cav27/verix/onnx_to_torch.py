#!/usr/bin/env python3
"""
The CNN (ONNX) models of SpEXplAIn as torch.nn.Sequential, and as ONNX networks for VeriX-plus.

The models are sequential: Conv, Relu, AveragePool, Flatten and Gemm, inputs (1, C, H, W).

Usage (a check of the conversion)
-----
  python onnx_to_torch.py <model.onnx>...
"""

import sys

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper, shape_inference


def _attributes(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def _check_sequential(model):
    """The nodes must form a chain from the input to the output, each with one input apart from the weights."""
    weights = {t.name for t in model.graph.initializer}
    current = model.graph.input[0].name
    for node in model.graph.node:
        inputs = [i for i in node.input if i not in weights]
        if inputs != [current] or len(node.output) != 1:
            raise ValueError(f'not a sequential model at the node {node.name} ({node.op_type})')
        current = node.output[0]
    if current != model.graph.output[0].name:
        raise ValueError('the last node is not the output')


def _symmetric_pads(node, pads):
    """The pads (begin and end of each axis) as those of torch, which are the same at both ends."""
    half = len(pads) // 2
    if list(pads[:half]) != list(pads[half:]):
        raise ValueError(f'{node.op_type} {node.name}: asymmetric pads {pads}')
    return tuple(pads[:half])


def _avg_pool_weight(channels, kernel):
    """The weight of the Conv equal to AveragePool with <kernel> over <channels> (each channel averaged on its own)."""
    weight = np.zeros((channels, channels, *kernel), dtype=np.float32)
    for i in range(channels):
        weight[i, i] = 1.0 / np.prod(kernel)
    return weight


def onnx_to_torch(path, avg_pool_as_conv=False):
    """The ONNX model at <path> as a torch.nn.Sequential of the same layers (inputs (N, C, H, W));
    with <avg_pool_as_conv>, AveragePool as the equal Conv (as onnx_for_verix): the bounds of auto_LiRPA of
    AveragePool fail on some models (e.g. gtsrb NAB2: "view size is not compatible with input tensor's size")."""
    model = onnx.load(path)
    _check_sequential(model)
    weights = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    channels = model.graph.input[0].type.tensor_type.shape.dim[1].dim_value

    layers = []
    for node in model.graph.node:
        attrs = _attributes(node)
        op = node.op_type
        if op == 'Conv':
            w = weights[node.input[1]]
            b = weights[node.input[2]] if len(node.input) > 2 else None
            if attrs.get('group', 1) != 1 or any(d != 1 for d in attrs.get('dilations', [1, 1])):
                raise ValueError(f'Conv {node.name}: groups or dilations are not supported')
            conv = torch.nn.Conv2d(w.shape[1], w.shape[0], kernel_size=tuple(w.shape[2:]),
                                   stride=tuple(attrs.get('strides', [1, 1])),
                                   padding=_symmetric_pads(node, attrs.get('pads', [0, 0, 0, 0])),
                                   bias=b is not None)
            conv.weight.data = torch.tensor(w)
            if b is not None:
                conv.bias.data = torch.tensor(b)
            layers.append(conv)
            channels = w.shape[0]
        elif op == 'Relu':
            layers.append(torch.nn.ReLU())
        elif op == 'AveragePool':
            if attrs.get('ceil_mode', 0) or any(attrs.get('pads', [0, 0, 0, 0])):
                raise ValueError(f'AveragePool {node.name}: padding or ceil_mode is not supported')
            kernel = tuple(attrs['kernel_shape'])
            stride = tuple(attrs.get('strides', kernel))
            if avg_pool_as_conv:
                conv = torch.nn.Conv2d(channels, channels, kernel_size=kernel, stride=stride, bias=False)
                conv.weight.data = torch.tensor(_avg_pool_weight(channels, kernel))
                layers.append(conv)
            else:
                layers.append(torch.nn.AvgPool2d(kernel_size=kernel, stride=stride))
        elif op == 'Flatten':
            if attrs.get('axis', 1) != 1:
                raise ValueError(f'Flatten {node.name}: only axis 1 is supported')
            layers.append(torch.nn.Flatten())
        elif op == 'Gemm':
            w = weights[node.input[1]]
            b = weights[node.input[2]] if len(node.input) > 2 else None
            if attrs.get('alpha', 1.0) != 1.0 or attrs.get('beta', 1.0) != 1.0 or attrs.get('transA', 0):
                raise ValueError(f'Gemm {node.name}: only alpha = beta = 1 and no transA are supported')
            if not attrs.get('transB', 0):
                w = w.T
            linear = torch.nn.Linear(w.shape[1], w.shape[0], bias=b is not None)
            linear.weight.data = torch.tensor(w)
            if b is not None:
                linear.bias.data = torch.tensor(b)
            layers.append(linear)
        else:
            raise ValueError(f'unsupported operation {op} ({node.name})')

    return torch.nn.Sequential(*layers)


def onnx_for_verix(path):
    """The ONNX model at <path> as VeriX-plus and Marabou take it: the inputs (1, H, W, C), i.e. the channels
    of each pixel together, transposed to the (1, C, H, W) of the model; AveragePool, which the ONNX parser
    of Marabou does not support, as the equal Conv (each channel averaged on its own)."""
    model = shape_inference.infer_shapes(onnx.load(path))
    _check_sequential(model)
    graph = model.graph
    shapes = {vi.name: [d.dim_value for d in vi.type.tensor_type.shape.dim]
              for vi in list(graph.value_info) + list(graph.input) + list(graph.output)}

    input_name = graph.input[0].name
    _, c, h, w = shapes[input_name]
    nodes = [helper.make_node('Transpose', ['input_nhwc'], [input_name], perm=[0, 3, 1, 2])]
    initializers = list(graph.initializer)
    for node in graph.node:
        if node.op_type != 'AveragePool':
            nodes.append(node)
            continue
        attrs = _attributes(node)
        kernel = attrs['kernel_shape']
        weight = _avg_pool_weight(shapes[node.input[0]][1], kernel)
        weight_name = node.name + '_avg_weight'
        initializers.append(numpy_helper.from_array(weight, name=weight_name))
        nodes.append(helper.make_node('Conv', [node.input[0], weight_name], list(node.output), name=node.name,
                                      kernel_shape=kernel, strides=attrs.get('strides', kernel),
                                      pads=[0, 0, 0, 0]))

    new_graph = helper.make_graph(
        nodes, graph.name, [helper.make_tensor_value_info('input_nhwc', onnx.TensorProto.FLOAT, [1, h, w, c])],
        list(graph.output), initializers)
    new_model = helper.make_model(new_graph, opset_imports=model.opset_import)
    new_model.ir_version = model.ir_version
    onnx.checker.check_model(new_model)
    return new_model


def check_conversion(path, n_samples=8, seed=0, rtol=1e-5):
    """The largest difference of the outputs of the torch models (with AveragePool and as Conv) and of the ONNX
    network for VeriX-plus from those of the ONNX model, on random inputs in [0,1], relative to the largest output (at least 1);
    raises an error if larger than <rtol>."""
    import onnxruntime as ort

    original = ort.InferenceSession(path)
    name = original.get_inputs()[0].name
    shape = original.get_inputs()[0].shape
    verix = ort.InferenceSession(onnx_for_verix(path).SerializeToString())
    torch_models = [onnx_to_torch(path).eval(), onnx_to_torch(path, avg_pool_as_conv=True).eval()]

    rng = np.random.default_rng(seed)
    diff = 0.0
    scale = 1.0
    for _ in range(n_samples):
        x = rng.random(shape, dtype=np.float32)
        expected = original.run(None, {name: x})[0]
        scale = max(scale, np.abs(expected).max())
        with torch.no_grad():
            for torch_model in torch_models:
                diff = max(diff, np.abs(torch_model(torch.from_numpy(x)).numpy() - expected).max())
        diff = max(diff, np.abs(verix.run(None, {'input_nhwc': np.moveaxis(x, 1, -1)})[0] - expected).max())
    if diff > rtol * scale:
        raise ValueError(f'{path}: the converted models differ by {diff} (outputs up to {scale})')
    return diff / scale


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        sys.exit(1)
    for path in sys.argv[1:]:
        print(f'{path}: {check_conversion(path):.2e}')
