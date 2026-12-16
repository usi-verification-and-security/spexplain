# The neuron variables _l<k>_n<j> of explanations (auxiliaries for the activation of the neuron j of the hidden layer
# k, from 1, as printed by the engine): the case splits of their ReLU relations are resolved by the branch that the
# explanation implies (see formula.parse)

import numpy as np
import scipy.optimize

from .. import Error

# Of the implication of the condition of a branch, relative to the coefficients of the condition: only absorbs the
# floating-point errors of the LP (about 1e-15 where the explanation forces the phase, at least about 1 otherwise)
IMPLICATION_TOLERANCE = 1e-9


def implies(A, B, objective, const, n_inputs, layers):
    """Whether A z <= B implies objective z + const <= 0 (up to the tolerance, relative to the objective), with the
    inputs within [0,1], the neuron variables (of the integer layers) nonnegative, and the others (the placeholders
    of formula.parse) free."""
    bounds = [(0, 1)] * n_inputs + [(0, None) if float(k).is_integer() else (None, None) for k in layers[n_inputs:]]
    # Scaled by its largest coefficient, as the rows of the explanations (their coefficients may differ by many orders
    # of magnitude, e.g. the exact values of the tiny weights)
    scale = np.abs(objective).max(initial=0) or 1
    res = scipy.optimize.linprog(-objective / scale, A_ub=A, b_ub=B, bounds=bounds, method='highs')
    if res.status == 2:
        raise Error('The explanation is empty')
    if res.status == 3:
        return False
    if res.status != 0:
        raise Error(f'Linear programming failed: {res.message}')
    tolerance = IMPLICATION_TOLERANCE * max(1, np.abs(objective).sum())
    return -res.fun * scale + const <= tolerance
