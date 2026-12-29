#!/usr/bin/env python3
# The outputs of an ONNX model on the first sample of a dataset, by the reference implementation of ONNX
# (onnx.reference), as JSON for cora_explain_dataset.m (its option Check), which checks the network of CORA (of
# neuralNetwork/readONNXNetwork) against them.
# USAGE: onnx_reference.py <model.onnx> <dataset.csv>
#   <model.onnx>   with one input, e.g. of the shape [1, C, H, W] (as the CNN models of the benchmark)
#   <dataset.csv>  with a header, the features (as the input of the model, row-major, e.g. channel after channel,
#                  row after row) and the label in the last column
# The JSON (to stdout): {"input": [<the features of the first sample>], "output": [<the outputs of the model>]}.
# Needs the Python packages onnx and numpy (e.g. python3-onnx).
import csv
import json
import sys

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator


def main():
    if len(sys.argv) != 3:
        sys.exit(f'USAGE: {sys.argv[0]} <model.onnx> <dataset.csv>')
    model_file, dataset_file = sys.argv[1:]
    try:
        with open(dataset_file, newline='') as f:
            rows = csv.reader(f)
            next(rows)
            x = [float(v) for v in next(rows)[:-1]]

        model = onnx.load(model_file)
        initializers = {i.name for i in model.graph.initializer}
        inputs = [i for i in model.graph.input if i.name not in initializers]
        if len(inputs) != 1:
            raise ValueError('not one input')
        shape = [d.dim_value if d.HasField('dim_value') else 1 for d in inputs[0].type.tensor_type.shape.dim]
        if int(np.prod(shape)) != len(x):
            raise ValueError(f'{dataset_file}: {len(x)} features, but the input is of the shape {shape}')
        dtype = onnx.helper.tensor_dtype_to_np_dtype(inputs[0].type.tensor_type.elem_type)
        y = ReferenceEvaluator(model).run(None, {inputs[0].name: np.reshape(np.asarray(x, dtype=dtype), shape)})[0]
    except Exception as e:  # e.g. not an ONNX file, not a dataset of the model
        sys.exit(f'{model_file}: {e}')
    json.dump({'input': x, 'output': np.ravel(y).astype(float).tolist()}, sys.stdout)


if __name__ == '__main__':
    main()
