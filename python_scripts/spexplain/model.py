# Neural network classifiers in the NNet format, evaluated as in the engine:
# ReLU hidden layers, a linear output layer, the normalization information is ignored;
# a single output means a binary classification (class 1 iff the output is >= 0), otherwise the maximal output;
# the weights and biases are the floats of the executed network (the decimals rounded to the nearest ones),
# and the network is evaluated in them, with the samples converted to them

from fractions import Fraction

import numpy as np

from . import Error

# The floating-point types of the executed networks (cf. SPEXPLAIN_NETWORK_FLOAT of the engine)
NETWORK_FLOATS = {'float32': np.float32, 'float64': np.float64}
DEFAULT_NETWORK_FLOAT = 'float32'


def read_nnet_decimals(path):
    """The weights and biases of the NNet file as the lists of their decimals, per layer."""
    with open(path) as f:
        lines = (line for line in f if not line.startswith('//'))
        n_layers = int(next(lines).split(',')[0])
        sizes = [int(x) for x in next(lines).split(',')[:n_layers + 1]]
        # The obsolete flag, the minimums, maximums, means and ranges of the inputs
        for _ in range(5):
            next(lines)
        weights, biases = [], []
        for k in range(n_layers):
            weights.append([next(lines).split(',')[:sizes[k]] for _ in range(sizes[k + 1])])
            biases.append([next(lines).split(',')[0] for _ in range(sizes[k + 1])])
    return weights, biases


def decimals_to_floats(decimals, dtype):
    """The nearest floats of the type to the decimals (ties to even), as the engine parses them;
    not through the nearest doubles: rounding twice may differ when the double is a midpoint of the floats."""
    doubles = np.array(decimals, dtype=np.float64)
    floats = doubles.astype(dtype)
    if dtype == np.float64:
        return floats
    inexact = floats.astype(np.float64) != doubles
    # The neighbor of the float towards the double, and their midpoint (exact in doubles)
    neighbors = np.nextafter(floats, np.where(doubles > floats, np.inf, -np.inf).astype(dtype))
    midpoints = (floats.astype(np.float64) + neighbors.astype(np.float64)) / 2
    # Otherwise the double and the decimal are on the same side of the midpoint
    for idx in zip(*np.nonzero(inexact & (doubles == midpoints))):
        exact, midpoint = Fraction(np.asarray(decimals)[idx].strip()), Fraction(midpoints[idx])
        if exact != midpoint and (exact > midpoint) == (neighbors[idx] > floats[idx]):
            floats[idx] = neighbors[idx]
    return floats


class Model:
    def __init__(self, path, network_float=DEFAULT_NETWORK_FLOAT):
        self.dtype = NETWORK_FLOATS[network_float]
        try:
            weights, biases = read_nnet_decimals(str(path))
            self.weights = [decimals_to_floats(w, self.dtype) for w in weights]
            self.biases = [decimals_to_floats(b, self.dtype) for b in biases]
        except (ValueError, IndexError, StopIteration):
            raise Error(f'Invalid model in the NNet format: {path}')

    def n_inputs(self):
        return self.weights[0].shape[1]

    def n_classes(self):
        n_outputs = self.weights[-1].shape[0]
        return 2 if n_outputs == 1 else n_outputs

    def outputs(self, X):
        """The output values of the samples given by the rows of X, as executed: the samples converted to the
        floats of the network, and all the arithmetic in them."""
        values = np.asarray(X, dtype=np.float64).astype(self.dtype)
        for k, (w, b) in enumerate(zip(self.weights, self.biases)):
            values = values @ w.T + b
            if k < len(self.weights) - 1:
                values = np.maximum(values, self.dtype(0))
        return values

    def classify(self, X):
        """The classes of the samples given by the rows of X."""
        values = self.outputs(X)
        if values.shape[1] == 1:
            return (values[:, 0] >= 0).astype(int)
        return np.argmax(values, axis=1)
