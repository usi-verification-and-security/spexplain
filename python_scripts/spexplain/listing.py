# Action list: lists the variables, the samples, or the classes of a dataset, or the layers of a model,
# one row per item
# Named listing, not list, which would shadow the built-in list where it is imported

import argparse
import io
import os
import re
import shlex
import shutil
import subprocess
import sys

from . import Error
from .cli import print_rows
from .interpret import warn

# The maximal number of the variables of the samples listed by default
MAX_DEFAULT_VARS = 20

# The tolerance of the values of the dataset outside their domains
DOMAIN_TOLERANCE = 1e-9

# The items that can be listed, with their arguments and descriptions
TARGETS = {
    'vars': ('[<var>...] <dataset>',
             'the variables x<i> of the dataset with the names and the domains of their features'),
    'samples': ('[<sel>...] <dataset>', 'the samples of the dataset (from 1) with their values and expected classes, '
                                         'also computed by a model'),
    'classes': ('<dataset>', 'the classes of the dataset (from 0) with their names'),
    'layers': ('<nn_model_fn>', 'the layers of the model in the NNet format and the classification by its outputs'),
}

# The options of all targets: (flags, keyword arguments, the targets where they are used, whether it is specific);
# the help may differ by the targets (a dictionary);
# the other targets accept them but do not show them in their help: a specific option selects or limits the listed
# items, so it is an error there, the others only add information, so they are ignored with a warning
OPTIONS = [
    (('--domains',), dict(metavar='<file>',
                          help='CSV file with the domains of the features in the real units (columns Min, Max, '
                               'optionally Var, Feature), otherwise normalized to [0,1]'),
     ('vars', 'samples'), False),
    (('--vars',), dict(metavar='<var>[,<var>]...',
                       help="select the variables, each '<var>' is 'x<i>' or 'x<i>-x<j>' (from 1)"),
     ('vars', 'samples'), True),
    (('-n', '--max-samples'), dict(type=int, metavar='<int>', help='maximum no. samples to be listed'),
     ('samples',), True),
    (('--model',), dict(metavar='<nn_model_fn>',
                        help={'samples': 'the classifier in the NNet format, for the computed classes',
                              'classes': 'the classifier in the NNet format, for the number of the classes'}),
     ('samples', 'classes'), False),
    (('--network-float',), dict(choices=('float32', 'float64'),
                                help='the floating-point type of the executed network, in which --model is '
                                     'evaluated (default: float32)'),
     ('samples',), False),
    (('--no-pager',), dict(action='store_true',
                           help='do not page the output (default: through $PAGER or less if on a terminal)'),
     tuple(TARGETS), False),
]


def info(msg):
    print(f'spexplain: info: {msg}', file=sys.stderr)


def print_usage(file=sys.stdout):
    print('usage: spexplain list <target> <args> [<options>]', file=file)
    print('TARGETS:', file=file)
    print_rows([(f'{target}:', args, desc) for target, (args, desc) in TARGETS.items()], file=file)
    print("Use 'spexplain list <target> --help' to print the usage of a particular target.", file=file)


def make_parser(target):
    args, desc = TARGETS[target]
    parser = argparse.ArgumentParser(prog=f'spexplain list {target}', usage=f'%(prog)s {args} [<options>]',
                                     description=f'List {desc}.')
    if target == 'vars':
        parser.add_argument('args', nargs='+', metavar='[<var>...] <dataset>',
                            help="the selected variables (default: all), each '<var>' is 'x<i>' or 'x<i>-x<j>' "
                                 "(from 1), as in the parameter vars of the techniques; the dataset in the CSV format")
    elif target == 'samples':
        parser.add_argument('args', nargs='+', metavar='[<sel>...] <dataset>',
                            help="the selected samples (default: all), each '<sel>' is '<idx>' or '[<idx>]-[<idx2>]' "
                                 "(from 1), separated by spaces or commas, as in -i of interpret; "
                                 "the dataset in the CSV format")
    elif target == 'layers':
        parser.add_argument('model_file', metavar='<nn_model_fn>', help='the model in the NNet format')
    else:
        parser.add_argument('dataset', metavar='<dataset>', help='the dataset in the CSV format')
    for flags, kwargs, targets, _ in OPTIONS:
        if target not in targets:
            kwargs = dict(kwargs, help=argparse.SUPPRESS)
        elif isinstance(kwargs['help'], dict):
            kwargs = dict(kwargs, help=kwargs['help'][target])
        elif target == 'samples' and flags == ('--vars',):
            kwargs = dict(kwargs, help=kwargs['help'] + f', the columns (default: all, at most the first '
                                                        f'{MAX_DEFAULT_VARS} variables)')
        parser.add_argument(*flags, **kwargs)
    return parser


def check_options(target, opts):
    """The options not used by the target: an error if specific, otherwise ignored with a warning."""
    for flags, _, targets, specific in OPTIONS:
        dest = flags[-1].lstrip('-').replace('-', '_')
        if target in targets or getattr(opts, dest) is None:
            continue
        opt = '/'.join(flags)
        if specific:
            raise Error(f'Option {opt} is not supported by list {target}')
        warn(f'Option {opt} is ignored by list {target}')


def split_selectors(values):
    """The selectors given by the arguments separated by spaces or commas."""
    return [sel for value in values for sel in re.split(r'[\s,]+', value) if sel]


def selectors_and_dataset(opts):
    """The positional selectors before the dataset, and the dataset."""
    *selectors, dataset_file = opts.args
    return split_selectors(selectors), dataset_file


def domain_str(lower, upper):
    return f'[{lower:g}, {upper:g}]'


def check_domains(dataset, var_indices):
    """Warn if the values of the listed variables are outside their domains in any sample of the dataset."""
    import numpy as np

    # The domains of the values of the dataset, for now always normalized
    #+ the domains given by the option --domains, once they are not only for the output
    var_indices = list(var_indices)
    values = dataset.samples[:, var_indices]
    outside = (values < 0 - DOMAIN_TOLERANCE) | (values > 1 + DOMAIN_TOLERANCE)
    columns = np.flatnonzero(outside.any(axis=0))
    if len(columns):
        j = columns[0]
        k = np.flatnonzero(outside[:, j])[0]
        warn(f'The values of {len(columns)} of the listed variables are outside their domains '
             f'(e.g. x{var_indices[j] + 1}: {values[k, j]:g} in sample {k + 1})')


def list_vars(opts):
    from .dataset import Dataset
    from .interpret import formula

    selectors, dataset_file = selectors_and_dataset(opts)
    if opts.vars is not None:
        if selectors:
            raise Error('Option --vars conflicts with the variables given as the arguments')
        selectors = split_selectors([opts.vars])
    dataset = Dataset(dataset_file)
    n_vars = dataset.n_features()
    indices = formula.parse_vars(selectors, n_vars, 'list vars') if selectors else range(n_vars)
    check_domains(dataset, indices)

    names = dataset.feature_names
    domains = None
    #+ the option --domains also for the other actions (interpret), instead of --visualization-domains
    if opts.domains is not None:
        from .domains import Domains
        domains = Domains(opts.domains, dataset)
        names = domains.names

    rows = [('Var', 'Feature', 'Domain')]
    for i in indices:
        domain = domain_str(domains.lower[i], domains.upper[i]) if domains else domain_str(0, 1)
        rows.append((f'x{i + 1}', names[i] or '-', domain))
    return rows, ()


def load_model(path, dataset, network_float=None):
    """The classifier in the NNet format, checked against the dataset."""
    from .model import DEFAULT_NETWORK_FLOAT, Model

    model = Model(path, network_float or DEFAULT_NETWORK_FLOAT)
    if model.n_inputs() != dataset.n_features():
        raise Error(f'The number of the inputs of the model ({model.n_inputs()}) does not match the number '
                    f'of the features of the dataset ({dataset.n_features()})')
    names = dataset.class_names
    if names is not None and len(names) != model.n_classes():
        raise Error(f'The number of the names of the classes in the header of the dataset ({len(names)}) '
                    f'does not match the number of the classes of the model ({model.n_classes()})')
    if dataset.n_classes() > model.n_classes():
        raise Error(f'The expected classes of the dataset ({dataset.n_classes()}) are not covered by the classes '
                    f'of the model ({model.n_classes()})')
    return model


def class_str(c, names):
    """The name of the class with its number if the names are given, otherwise the default name."""
    from .dataset import default_class_name

    return f'{names[c]} ({c})' if names else default_class_name(c)


def list_samples(opts):
    import numpy as np

    from .dataset import Dataset
    from .interpret import formula, parse_samples_spec

    selectors, dataset_file = selectors_and_dataset(opts)
    dataset = Dataset(dataset_file)
    n_vars = dataset.n_features()
    indices = (parse_samples_spec(','.join(selectors), len(dataset)) if selectors
               else list(range(1, len(dataset) + 1)))
    if opts.max_samples is not None:
        indices = indices[:opts.max_samples]

    # By default, at most the first variables, followed by '...' if there are more
    trimmed = opts.vars is None and n_vars > MAX_DEFAULT_VARS
    if opts.vars is not None:
        var_indices = formula.parse_vars(split_selectors([opts.vars]), n_vars, 'list samples')
    else:
        var_indices = list(range(min(n_vars, MAX_DEFAULT_VARS)))
    if trimmed:
        info(f'Only the first {MAX_DEFAULT_VARS} of the {n_vars} variables are listed, select them by --vars')
    etc = ['...'] if trimmed else []
    check_domains(dataset, var_indices)

    domains = None
    if opts.domains is not None:
        from .domains import Domains
        domains = Domains(opts.domains, dataset)
        info(f'The values are rescaled to the domains of {opts.domains}, they are not the values of the dataset')

    names = dataset.class_names
    # Checks that the names in the header cover the expected classes
    dataset.n_classes()
    model = None
    if opts.model is None and opts.network_float is not None:
        warn('Option --network-float is ignored without --model')
    if opts.model is not None:
        model = load_model(opts.model, dataset, opts.network_float)
        computed = model.classify(dataset.samples[np.array(indices, dtype=int) - 1]) if indices else []

    header = ['Sample', *[f'x{i + 1}' for i in var_indices], *etc, 'Expected']
    # The domains of the variables
    domain_row = ['', *[domain_str(domains.lower[i], domains.upper[i]) if domains else domain_str(0, 1)
                        for i in var_indices], *etc, '']
    if model:
        header += ['Computed', '']
        domain_row += ['', '']
    rows = [header, domain_row] if var_indices else [header]
    for k, idx in enumerate(indices):
        values = dataset.samples[idx - 1]
        if domains:
            values = domains.scale(values)
        expected = int(dataset.labels[idx - 1])
        row = [str(idx), *[f'{values[i]:.4g}' for i in var_indices], *etc, class_str(expected, names)]
        if model:
            # Marked if misclassified
            c = int(computed[k])
            row += [class_str(c, names), '!' if c != expected else '']
        rows.append(row)
    return rows, range(1, 1 + len(var_indices))


def list_classes(opts):
    from .dataset import Dataset, default_class_name

    dataset = Dataset(opts.dataset)
    names = dataset.class_names
    # The number of the classes of the model, otherwise of the names in the header, otherwise estimated
    if opts.model is not None:
        n_classes = load_model(opts.model, dataset).n_classes()
    else:
        n_classes = dataset.n_classes()
        if names is None:
            info(f'The number of the classes ({n_classes}) is estimated by the largest expected class of the dataset, '
                 'give the model by --model to know it')
    rows = [('Class', 'Name')]
    for c in range(n_classes):
        rows.append((str(c), names[c] if names else default_class_name(c)))
    return rows, ()


def list_layers(opts):
    from .model import Model

    # As evaluated by the engine
    model = Model(opts.model_file)
    rows = [('Layer', 'Size', 'Activation'), ('input', str(model.n_inputs()), '')]
    for weights in model.weights[:-1]:
        rows.append(('hidden', str(weights.shape[0]), 'ReLU'))
    n_outputs = model.weights[-1].shape[0]
    classification = 'binary: class 1 iff >= 0' if n_outputs == 1 else 'class: the maximal output'
    rows.append(('output', str(n_outputs), f'linear ({classification})'))
    return rows, ()


def page(text, use_pager=True):
    """Print the text, through a pager if the standard output is a terminal, as git does: $PAGER or less,
    with LESS=FRSX unless set (quit at once if it fits on one screen, chop long lines)."""
    pager = os.environ.get('PAGER', 'less')
    if use_pager and sys.stdout.isatty() and pager.strip() and shutil.which(shlex.split(pager)[0]):
        env = dict(os.environ)
        env.setdefault('LESS', 'FRSX')
        proc = subprocess.Popen(pager, shell=True, stdin=subprocess.PIPE, env=env, text=True)
        try:
            proc.stdin.write(text)
            proc.stdin.close()
        except BrokenPipeError:
            # The pager was quit before reading everything
            pass
        while True:
            try:
                proc.wait()
                return
            except KeyboardInterrupt:
                # Handled by the pager
                pass
    try:
        sys.stdout.write(text)
        sys.stdout.flush()
    except BrokenPipeError:
        # E.g. piped into head: the rest is discarded
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())


def main(args):
    if not args or args[0] in ('-h', '--help'):
        print_usage()
        return 0
    target, args = args[0], args[1:]
    if target not in TARGETS:
        raise Error(f'Unknown target of list: {target}\nAvailable: {", ".join(TARGETS)}')
    opts = make_parser(target).parse_intermixed_args(args)
    check_options(target, opts)

    if target == 'vars':
        rows, right = list_vars(opts)
    elif target == 'samples':
        rows, right = list_samples(opts)
    elif target == 'classes':
        rows, right = list_classes(opts)
    elif target == 'layers':
        rows, right = list_layers(opts)
    out = io.StringIO()
    print_rows(rows, file=out, right=right)
    page(out.getvalue(), not opts.no_pager)

    return 0
