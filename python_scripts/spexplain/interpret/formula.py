# Explanations as formulas in the SMT-LIB format, over the variables x1, ..., xN as in the engine

import re

import numpy as np

from .. import Error
from . import parse_smt2


def make_variables(n_vars):
    return ['x%d' % (n + 1) for n in range(n_vars)]


def parse_vars(args, n_vars, technique):
    """Parse the features 'x<i>' or ranges 'x<i>-x<j>' (from 1) into sorted indices (from 0)."""
    if not args:
        raise Error(f'Missing the features of parameter vars of {technique}')
    indices = set()
    for arg in args:
        m = re.fullmatch(r'x(\d+)(?:-x(\d+))?', arg)
        first, last = (int(m[1]), int(m[2] or m[1])) if m else (0, 0)
        if not 1 <= first <= last <= n_vars:
            raise Error(f'Invalid features for {n_vars} features: {arg}')
        indices.update(range(first - 1, last))
    return sorted(indices)


class NonConvexError(Error):
    """The explanation is not convex: not a conjunction of linear constraints over the inputs,
    or with a neuron variable that it does not fix."""


class UndefinedNeuronVarError(Error):
    """The explanation has neuron variables that it does not define (the engine defines all of them): it is
    incomplete, its meaning would depend on the network."""


# The neuron variables of explanations are their own auxiliaries (as printed by the engine), not the neurons of the
# network, whose names have no underscore prefix
_NEURON_VAR = re.compile(r'_l(\d+)_n(\d+)')
_NETWORK_NEURON_VAR = re.compile(r'l\d+_n\d+')
_ATOMS = ('<=', '>=', '=')
_NUMBER = re.compile(r'[-+]?[0-9.]+')


# The connectives that make an explanation not convex (in general)
_NON_CONVEX = {'or': 'a disjunction (or)', 'ite': 'an if-then-else (ite), i.e. a case split', '=>':
               'an implication (=>)', 'xor': 'a xor', 'distinct': 'a disequality (distinct)'}


def _check_convex(tree):
    """Fail unless the parsed explanation is a conjunction of (negated) linear atoms."""
    if not isinstance(tree, list) or not tree:
        raise Error(f'Invalid explanation: not a constraint: {tree}')
    op = tree[0]
    if op == 'and':
        for arg in tree[1:]:
            _check_convex(arg)
    elif op in _ATOMS:
        pass
    elif op == 'not' and len(tree) == 2 and isinstance(tree[1], list) and tree[1]:
        arg = tree[1]
        if arg[0] in ('<=', '>='):
            pass
        elif arg[0] in ('and', 'not') and len(arg) == 2:
            _check_convex(['not', arg[1]] if arg[0] == 'and' else arg[1])
        elif arg[0] == '=':
            raise NonConvexError('The explanation is not convex: it has a disequality (negated =)')
        elif arg[0] == 'and':
            raise NonConvexError('The explanation is not convex: it has a negated conjunction, i.e. a disjunction')
        elif arg[0] in _NON_CONVEX or arg[0] == 'not':
            raise NonConvexError(f'The explanation is not convex: it has a negated {arg[0]}')
        else:
            raise Error(f'Unsupported explanation: it has a negated {arg[0]}')
    elif op in _NON_CONVEX:
        raise NonConvexError(f'The explanation is not convex: it has {_NON_CONVEX[op]}')
    else:
        raise Error(f'Unsupported explanation: it has the operator {op}')


def _strip_annotations(tree, marked):
    """The tree without the annotations (! <term> <attribute>...); collects the neuron variables of the attributes
    :neuron <var> into marked."""
    if not isinstance(tree, list):
        return tree
    if tree and tree[0] == '!':
        if len(tree) < 2:
            raise Error(f'Invalid annotation: {tree}')
        attrs = tree[2:]
        for key, value in zip(attrs, attrs[1:]):
            if key == ':neuron' and isinstance(value, str):
                marked.add(value)
        return _strip_annotations(tree[1], marked)
    return [_strip_annotations(t, marked) for t in tree]


def _replace_ites(term, relations, label):
    if not isinstance(term, list):
        return term
    if term and term[0] == 'ite' and len(term) == 4:
        name = f'_ite{len(relations)}'
        # Reserve the index before the nested ones of the branches
        relations.append(None)
        then_, else_ = (_replace_ites(t, relations, label) for t in term[2:])
        relations[int(name[4:])] = (name, term[1], then_, else_, label)
        return name
    return [_replace_ites(t, relations, label) for t in term]


def _extract_relations(tree, relations):
    """The tree with the if-then-else terms of its conjuncts (= <term> <term>) replaced by placeholder variables
    _ite<i> (e.g. the ReLU relations of the unfixed neurons that the engine adds); collects (placeholder, condition,
    then, else, the neuron variables of the equality) into relations."""
    if tree[0] == 'and':
        return ['and'] + [_extract_relations(t, relations) for t in tree[1:]]
    if tree[0] == '=' and _has_ite(tree):
        # The neuron variables outside of the case splits: the ones that the relation defines
        label = sorted(v for v in _symbols(_replace_ites(tree, [], ''), set()) if neuron_var(v))
        return _replace_ites(tree, relations, ' '.join(label))
    return tree


def _has_ite(term):
    return isinstance(term, list) and bool(term) and (term[0] == 'ite' or any(_has_ite(t) for t in term[1:]))


def _resolve_relations(A, B, relations, variables, n_vars, layers):
    """Resolve the case splits of the relations: an explanation that implies the condition, or its negation (up to
    the tolerance), of a case split selects its branch, an equality of the placeholder (they are ReLUs, continuous,
    so either branch is right at the boundary); repeated until no more can be resolved, given the ones resolved.
    Otherwise the explanation is not convex (NonConvexError). Returns A z <= B with the equalities added."""
    # Only then needs scipy
    from . import neurons as neurons_
    pending = list(relations)
    while pending:
        resolved = []
        for rel in pending:
            name, cond, then_, else_, _ = rel
            try:
                rows = parse_smt2.interpret([cond], variables)
            except parse_smt2.NonLinearError as e:
                raise NonConvexError(f'The explanation is not convex: it has {e} in the condition of a case split')
            except ValueError as e:
                raise Error(f'Unsupported explanation: it has {e} in the condition of a case split')
            # rows r: r z + r_c >= 0
            if all(neurons_.implies(A, B, -r[:-1], -r[-1], n_vars, layers) for r in rows):
                branch = then_
            elif len(rows) == 1 and neurons_.implies(A, B, rows[0][:-1], rows[0][-1], n_vars, layers):
                branch = else_
            else:
                continue
            eq = parse_smt2.interpret([['=', name, branch]], variables)
            A = np.vstack([A, -eq[:, :-1]])
            B = np.concatenate([B, eq[:, -1]])
            resolved.append(rel)
        if not resolved:
            names = ' '.join(rel[4] or rel[0] for rel in pending[:5]) + (' ...' if len(pending) > 5 else '')
            raise NonConvexError('The explanation is not convex: it implies neither branch of the case splits '
                                 f'(ReLUs) of the neuron variables {names}')
        pending = [rel for rel in pending if rel not in resolved]
    return A, B


def _defined_by_equality(tree, acc):
    """The neuron variables v of the conjuncts (= v <term>) or (= <term> v) (the explicit definitions)."""
    if tree[0] == 'and':
        for arg in tree[1:]:
            _defined_by_equality(arg, acc)
    elif tree[0] == '=':
        acc.update(v for v in tree[1:] if isinstance(v, str) and neuron_var(v))
    return acc


def _defines(row, col, layers):
    """Whether the row defines the neuron variable of the column: it is the only one of the highest layer in the row
    (the network is feedforward, so a neuron depends only on the inputs and on the neurons of the previous layers).
    layers: of the columns, 0 for the inputs."""
    if row[col] == 0:
        return False
    row_layers = layers[row != 0]
    return np.count_nonzero(row_layers == layers[col]) == 1 and layers[col] == row_layers.max()


def _eliminate(A, B, columns, names, layers):
    """Eliminate the variables of the columns by their definitions: the equalities (pairs of opposite rows) of
    A z <= B that define them (see _defines), not e.g. the definitions of the neurons of the next layers."""
    # The eliminations keep the pairs opposite (the same multiple of the definition is subtracted from both)
    all_pairs = np.array(list(equalities(A, B).items()), dtype=int).reshape(-1, 2)
    for col in columns:
        pairs = [(i, j) for i, j in all_pairs[A[all_pairs[:, 0], col] != 0] if _defines(A[i], col, layers)]
        # Future work: the definitions by inequalities (e.g. the over-approximations of the ReLU)
        if not pairs:
            raise Error(f'The neuron variable {names[col]} is not defined by an equality (where it is the only '
                        'neuron variable of the highest layer); the definitions by inequalities (e.g. '
                        'over-approximations) are not supported yet')
        i, j = max(pairs, key=lambda ij: abs(A[ij[0], col]))
        row, b = A[i].copy(), B[i]
        rows = np.flatnonzero(A[:, col])
        factors = A[rows, col] / row[col]
        A[rows] -= np.outer(factors, row)
        B[rows] -= factors * b
        A[rows, col] = 0
    # The constraints without variables left
    constant = ~A.any(axis=1)
    if np.any(B[constant] < -1e-9 * np.maximum(1, np.abs(B[constant]))):
        raise Error('The explanation is empty after the elimination of the neuron variables')
    return A[~constant], B[~constant]


def _normalize(A, B):
    """Scale each row of A z <= B by its largest absolute coefficient (the rows without variables are kept).
    The exact coefficients of the engine can span many orders of magnitude (e.g. due to the tiny weights of a model),
    which the floating-point elimination and LPs (with absolute tolerances) do not handle otherwise."""
    scale = np.abs(A).max(axis=1, initial=0)
    scale[scale == 0] = 1
    return A / scale[:, None], B / scale


def _symbols(tree, acc):
    if isinstance(tree, list):
        for t in tree[1:]:
            _symbols(t, acc)
    elif not _NUMBER.fullmatch(tree):
        acc.add(tree)
    return acc


def neuron_var(var):
    """(layer, node from 0) of a neuron variable _l<layer>_n<node from 1> (as in the engine), otherwise None."""
    m = _NEURON_VAR.fullmatch(var)
    return (int(m[1]), int(m[2]) - 1) if m else None


def neuron_var_name(layer, node):
    return f'_l{layer}_n{node + 1}'


def parse(explanation, n_vars):
    """Parse the explanation into constraints A x <= B.

    It has to be convex (NonConvexError). Its neuron variables _l<k>_n<j> (auxiliaries of the explanation), if any:
    - those that it defines, by an equality (= _l<k>_n<j> <term>) or by the constraints annotated with
      (! <constraint> :neuron _l<k>_n<j>), or otherwise by an equality where it is the only neuron variable of the
      highest layer (e.g. the definitions of the engine, normalized by OpenSMT), are eliminated by their equalities
      (only by inequalities is not supported yet), without the model;
    - the relations with case splits (if-then-else, e.g. the ReLUs of the unfixed neurons that the engine adds) define
      them if the explanation implies the condition of one branch (up to the tolerance), otherwise it is not convex;
    - the others are not supported (UndefinedNeuronVarError): the explanation would be incomplete, its meaning would
      depend on the network.
    """
    try:
        tree = parse_smt2.parse(explanation)
    except ValueError as e:
        raise Error(f'Invalid explanation: {e}: {explanation[:100]}')
    if len(tree) != 1:
        raise Error(f'Invalid explanation: {explanation[:100]}')
    marked = set()
    tree = _strip_annotations(tree[0], marked)
    relations = []
    tree = _extract_relations(tree, relations)
    _check_convex(tree)

    variables = make_variables(n_vars)
    input_vars = set(variables)
    placeholders = [rel[0] for rel in relations]
    neurons = set()
    symbols = _symbols(tree, set())
    for _, cond, then_, else_, _ in relations:
        for t in (cond, then_, else_):
            _symbols(['', t], symbols)
    for var in symbols - set(placeholders):
        if var in input_vars:
            continue
        kj = neuron_var(var)
        if kj is None:
            if _NETWORK_NEURON_VAR.fullmatch(var):
                raise Error(f'The variable {var} of the explanation is a neuron of the network, not supported; '
                            'the neuron variables of explanations are _l<k>_n<j> (auxiliaries)')
            raise Error(f'Unknown variable in the explanation: {var}')
        neurons.add(kj)
    neurons = sorted(neurons)
    variables += [neuron_var_name(*kj) for kj in neurons] + placeholders

    try:
        parsed_ineq = parse_smt2.interpret([tree], variables)
    except parse_smt2.NonLinearError as e:
        raise NonConvexError(f'The explanation is not convex: it has {e}')
    except ValueError as e:
        raise Error(f'Unsupported explanation: it has {e}')
    A, B = _normalize(-parsed_ineq[:, :-1].astype(float), parsed_ineq[:, -1].astype(float))

    column = {kj: n_vars + i for i, kj in enumerate(neurons)}
    layers = np.array([0] * n_vars + [k for k, _ in neurons] + [0] * len(placeholders), dtype=float)
    if relations:
        index = {v: i for i, v in enumerate(variables)}
        # The nested ones (of the branches) come after the outer ones
        for name, cond, then_, else_, _ in reversed(relations):
            # Below the layer of its neuron, above the ones of its operands (as the inputs of the neurons)
            operands = _symbols(['', cond, then_, else_], set()) & set(index)
            layers[index[name]] = max((layers[index[v]] for v in operands), default=0) + 0.5
        A, B = _resolve_relations(A, B, relations, variables, n_vars, layers)
    defined = {neuron_var(v) for v in marked | _defined_by_equality(tree, set()) if neuron_var(v)}
    # Otherwise by the equalities that define them
    pairs = equalities(A, B)
    defined |= {kj for kj in neurons for i in pairs if _defines(A[i], column[kj], layers)}
    undefined = [kj for kj in neurons if kj not in defined]
    if undefined:
        names = ' '.join(neuron_var_name(*kj) for kj in undefined[:5]) + (' ...' if len(undefined) > 5 else '')
        raise UndefinedNeuronVarError(f'The explanation does not define the neuron variables {names}: it is '
                                      'incomplete (the engine defines all of them)')
    if neurons:
        eliminated = [column[kj] for kj in neurons if kj in defined]
        eliminated += [n_vars + len(neurons) + i for i in range(len(placeholders))]
        eliminated.sort(key=lambda col: layers[col])
        A, B = _eliminate(A, B, eliminated, variables, layers)
        A = A[:, :n_vars]
    return A, B


def _row_key(row, b):
    # Also identifies -0.0 with 0.0
    return (row + 0.0).tobytes() + np.float64(b + 0.0).tobytes()


def equalities(A, B):
    """The rows that form equalities with an opposite row: maps the first of each pair to the second."""
    first_of = {}
    pairs = {}
    for i, (row, b) in enumerate(zip(A, B)):
        j = first_of.pop(_row_key(-row, -b), None)
        if j is not None:
            pairs[j] = i
        else:
            first_of.setdefault(_row_key(row, b), i)
    return pairs


def substitute(A, B, fixed):
    """Substitute the values for the variables {index: value} in the constraints A x <= B.

    The columns of the fixed variables become zero, the constraints without variables are removed,
    fail if any of them is violated.
    """
    A, B = A.copy(), B.copy()
    for i, v in fixed.items():
        B -= A[:, i] * v
        A[:, i] = 0
    constant = ~A.any(axis=1)
    if np.any(B[constant] < 0):
        raise Error('The explanation is empty after the substitution')
    return A[~constant], B[~constant]


def fix(A, B, fixed):
    """Add the equalities of the variables {index: value} to the constraints A x <= B."""
    n_vars = A.shape[1]
    rows, rhs = [A], [B]
    for i, v in fixed.items():
        e = np.zeros(n_vars)
        e[i] = 1
        rows += [e[None, :], -e[None, :]]
        rhs += [[v], [-v]]
    return np.vstack(rows), np.concatenate(rhs)


def is_interval(A):
    """Whether each constraint bounds just a single variable."""
    return np.all(np.count_nonzero(A, axis=1) == 1)


def interval_bounds(A, B):
    """The lower and the upper bounds of an interval explanation, within the domains [0,1]."""
    n_vars = A.shape[1]
    lower = np.zeros(n_vars)
    upper = np.ones(n_vars)

    for row, b in zip(A, B):
        dim = np.flatnonzero(row)[0]
        bound = b / row[dim]
        if row[dim] > 0:
            upper[dim] = min(upper[dim], bound)
        else:
            lower[dim] = max(lower[dim], bound)

    return lower, upper


def to_point(explanation, n_vars):
    """The point if the explanation fixes all variables, otherwise fail."""
    A, B = parse(explanation, n_vars)
    if is_interval(A):
        lower, upper = interval_bounds(A, B)
        if np.array_equal(lower, upper):
            return lower
    raise Error('The explanation is not a point')


def _number(v):
    # SMT-LIB does not allow the scientific notation of decimals nor negative literals;
    # the shortest representation that is parsed back to the same float
    s = np.format_float_positional(abs(v), trim='0')
    return '(- %s)' % s if v < 0 else s


def from_point(point):
    """The explanation that fixes all variables to the point."""
    return '(and %s)' % ' '.join('(= x%d %s)' % (n + 1, _number(v)) for n, v in enumerate(point))


def _linear(row):
    terms = ['x%d' % (j + 1) if row[j] == 1 else '(* %s x%d)' % (_number(row[j]), j + 1) for j in np.flatnonzero(row)]
    return terms[0] if len(terms) == 1 else '(+ %s)' % ' '.join(terms)


def segment_constraints(p, q):
    """The constraints A x <= B of the segment between the points.

    The features that differ are expressed linearly in the first of them (the reference),
    which is bounded by the endpoints; the other features are fixed.
    """
    n_vars = p.size
    varying = np.flatnonzero(p != q)
    A, B = fix(np.empty((0, n_vars)), np.empty(0), {i: p[i] for i in range(n_vars) if p[i] == q[i]})
    if varying.size == 0:
        return A, B

    k = varying[0]
    rows, rhs = [A], [B]
    for j in varying[1:]:
        # x_j = p_j + c (x_k - p_k)
        c = (q[j] - p[j]) / (q[k] - p[k])
        e = np.zeros(n_vars)
        e[j], e[k] = 1, -c
        rows += [e[None, :], -e[None, :]]
        rhs += [[p[j] - c * p[k]], [c * p[k] - p[j]]]
    e = np.zeros(n_vars)
    e[k] = 1
    rows += [e[None, :], -e[None, :]]
    rhs += [[max(p[k], q[k])], [-min(p[k], q[k])]]
    return np.vstack(rows), np.concatenate(rhs)


def from_segment(p, q):
    """The explanation of the segment between the points."""
    return from_constraints(*segment_constraints(p, q))


def from_constraints(A, B):
    """The explanation of the constraints A x <= B, with the pairs of opposite constraints as equalities."""
    pairs = equalities(A, B)
    seconds = set(pairs.values())
    atoms = []
    for i, (row, b) in enumerate(zip(A, B)):
        if i in seconds:
            continue
        atoms.append('(%s %s %s)' % ('=' if i in pairs else '<=', _linear(row), _number(b)))
    return '(and %s)' % ' '.join(atoms)
