# Action interpret: runs the Explanation Interpreter on stored explanations of samples

import argparse
import re
import sys
from pathlib import Path

from .. import Error

# Extraction techniques, each determines its default visualization
EXTRACTIONS = {
    'slice': 'fspace',
    'diam': 'fspace',
    'norm': 'pixel',
}

# Visualization techniques, which can also be applied directly
VISUALIZATIONS = ('fspace', 'pixel', 'mathexpr')

# The techniques and their parameters in the help, as in the engine
TECHNIQUES_HELP = """\
technique spec: '<name>[ <param>[, <param>]...]'
extraction techniques and possible parameters [default visualization]:
       slice: vars x<i> x<j>  [fspace]
        diam: vars x<i> x<j>, max  [fspace]
        norm: min, inv, max (the points in their order, default: min)  [pixel]
visualization techniques and possible parameters:
      fspace: vars x<i> x<j> (default after an extraction: its features)
       pixel: center (the sample in between the points, otherwise first)
    mathexpr: vars x<i>[-x<j>]..., digits <int>, param (default: digits 2)
examples: 'norm inv', 'diam vars x1 x10', 'mathexpr vars x1-x9, digits 3'
the variables x<i>, the samples, and the classes of a dataset: spexplain list vars|samples|classes <dataset>"""

DEFAULT_OUTPUT_EXPLANATIONS = 'tphi.txt'
# The default names of the files with the explanations, of explain and of interpret
DEFAULT_EXPLANATIONS_FILES = ('phi.txt', DEFAULT_OUTPUT_EXPLANATIONS)
DEFAULT_OUTPUT_VISUALIZATIONS = {
    'fspace': 'timg.png',
    'pixel': 'timg.png',
    'mathexpr': 'tphi.tex',
}

# Same as in the engine, e.g. if a timeout was reached
INVALID_EXPLANATION = '<null>'


def parse_technique_spec(spec):
    """Parse the technique spec '<name>[ <param>[, <param>]...]' as in the engine, e.g. 'norm inv'."""
    name, _, rest = spec.strip().partition(' ')
    params = [param.strip() for param in rest.split(',')] if rest.strip() else []
    if name not in EXTRACTIONS and name not in VISUALIZATIONS:
        raise Error(f'Unknown technique: {name}\nAvailable: {", ".join([*EXTRACTIONS, *VISUALIZATIONS])}')
    if not all(params):
        raise Error(f'Empty parameter of the technique: {spec}')
    return name, params


def parse_samples_spec(spec, n_samples):
    """Parse '<sel>[,<sel>]...' where each '<sel>' is '<idx>', '<idx>-<idx2>', '<idx>-' or '-<idx2>' (from 1)."""
    indices = set()
    for sel in spec.split(','):
        first, dash, last = sel.partition('-')
        try:
            first = int(first) if first else 1
            last = (int(last) if last else n_samples) if dash else first
        except ValueError:
            raise Error(f'Invalid samples specification: {spec}')
        if not sel.strip('-') or not 1 <= first <= last <= n_samples:
            raise Error(f'Invalid samples specification for {n_samples} samples: {spec}')
        indices.update(range(first, last + 1))
    return sorted(indices)


def count_lines(path):
    with open(path) as f:
        return sum(1 for _ in f)


def read_explanations(path, indices):
    """The explanations of the samples, assuming that the file contains one explanation per sample."""
    wanted = set(indices)
    with open(path) as f:
        return {idx: line.strip() for idx, line in enumerate(f, start=1) if idx in wanted}


class _NoValidExplanation(Exception):
    """None of the explanations of the sample remains valid (all are not convex or invalid)."""


def warn(msg):
    print(f'spexplain: warning: {msg}', file=sys.stderr)


def split_visualize_value(args):
    """Let '--visualize' without the value not take the next argument if it is not a visualization spec."""
    args = list(args)
    for k, arg in enumerate(args[:-1]):
        following = args[k + 1]
        if arg == '--visualize' and not following.startswith('-') and following.split()[:1] != [] \
                and following.split()[0] not in VISUALIZATIONS:
            args[k] = '--visualize='
    return args


def make_labels(paths):
    """Labels of the explanations from their paths without the common prefixes and suffixes of all of them.

    The paths are split at '/' and '_', e.g. 'guide-all/itp_aweak_bstrong.phi.txt'
    and 'fix-all/itp_aweak_bstrong.phi.txt' result in 'guide-all' and 'fix-all'.
    """
    names = [re.sub(r'(\.phi)?\.txt$', '', str(path)) for path in paths]
    tokens = [re.split(r'([/_])', name) for name in names]
    min_len = min(map(len, tokens))
    prefix = 0
    while prefix < min_len and all(t[prefix] == tokens[0][prefix] for t in tokens):
        prefix += 1
    suffix = 0
    while suffix < min_len - prefix and all(t[-1 - suffix] == tokens[0][-1 - suffix] for t in tokens):
        suffix += 1
    labels = [''.join(t[prefix:len(t) - suffix]).strip('/_') for t in tokens]
    return [label or Path(name).name for label, name in zip(labels, names)]


def _strip_default_basename(path):
    """The path without a default basename at the start of its name, e.g. 'out/tphi_min.txt' results in 'out/min.txt'.

    The rest of the name must not be empty, e.g. 'tphi_.txt' is kept.
    """
    path = Path(path)
    for stem in (Path(file).stem for file in DEFAULT_EXPLANATIONS_FILES):
        rest = path.name[len(stem) + 1:]
        if path.name.startswith(stem + '_') and rest and not rest.startswith('.'):
            return path.with_name(rest)
    return path


def default_labels(paths, default='Explanation'):
    """Labels of the explanations from their paths without a default basename (see make_labels).

    A single path is labelled by the rest of its name only if it starts with a default basename, otherwise
    by the default, e.g. 'tphi_min.txt' results in 'min', and 'tphi.txt' or 'fix-all/itp.phi.txt' in the default.
    """
    stripped = [_strip_default_basename(path) for path in paths]
    if len(paths) == 1 and stripped[0] == Path(paths[0]):
        return [_with_epsilon(default, _epsilon(paths[0]))]
    # The epsilons apart, so that the rest of the names have their common parts also if the epsilons differ
    epsilons = [_epsilon(path) for path in stripped]
    names = [re.sub(r'(?:^|(?<=/)|_)eps[0-9.]+((\.phi)?\.txt)$', r'\1', str(path)) for path in stripped]
    labels = make_labels(names) if paths else []
    return [_with_epsilon(label, epsilon) for label, epsilon in zip(labels, epsilons)]


def _epsilon(path):
    """The epsilon of the explanations (in percent) if their name ends with 'eps<percent>', e.g.
    'fix-all/itp_eps5.phi.txt' or 'verix/eps5.phi.txt', otherwise None.
    """
    stem = re.sub(r'(\.phi)?\.txt$', '', Path(path).name)
    match = re.search(r'(?:^|_)eps([0-9.]+)$', stem)
    return match[1] if match else None


def _with_epsilon(label, epsilon):
    """The label with the epsilon, which may differ between the explanations of one plot,
    e.g. 'fix-all' results in 'fix-all (ε=5%)'; not with 100%, which restricts nothing.
    """
    if epsilon is None or float(epsilon) == 100:
        return label
    return f'{label} (ε={epsilon}%)' if label else f'ε={epsilon}%'


def output_kind_file(base, kind):
    """The output of the explanations of the kind, e.g. 'tphi_min.txt'."""
    base = Path(base)
    return str(base.with_name(f'{base.stem}_{kind}{base.suffix}'))


def with_progress(results, titles, report):
    """Yields the results of the steps, reporting the title of each before it is computed."""
    for title in titles:
        report(title)
        yield next(results)


def output_file(base, idx):
    base = Path(base)
    return base.with_name(f'{base.stem}_s{idx}{base.suffix}')


class HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Also keeps the line breaks in the help of the arguments, each line is wrapped separately."""

    def _split_lines(self, text, width):
        return [line for part in text.splitlines() for line in super()._split_lines(part, width)]


def make_parser():
    parser = argparse.ArgumentParser(
        prog='spexplain interpret',
        usage='%(prog)s [<explanation>...] <technique_spec> [<dataset>] [<options>]',
        # Not wrapped by the formatter
        description='Interpret stored explanations of samples\nusing an extraction or a visualization technique.',
        epilog=TECHNIQUES_HELP,
        formatter_class=HelpFormatter,
    )
    parser.add_argument('args', nargs='+', metavar='[<explanation>...] <technique_spec> [<dataset>]',
                        help='<explanation>: file with the explanations in the SMT-LIB2 format, one per sample '
                             '(e.g. phi.txt); can be omitted with a visualization technique; '
                             'more of them only for fspace\n'
                             '<technique_spec>: extraction or visualization technique (see below)\n'
                             '<dataset>: CSV file with the samples')
    parser.add_argument('-i', '--samples', metavar='<sel>[,<sel>]...',
                        help="only process the given samples, each '<sel>' is '<idx>' or '[<idx>]-[<idx2>]' (from 1)")
    parser.add_argument('-n', '--max-samples', type=int, metavar='<int>', help='maximum no. samples to be processed')
    parser.add_argument('-e', '--output-explanations', metavar='<file>',
                        help=f'output the extracted explanations into the file (default: {DEFAULT_OUTPUT_EXPLANATIONS} '
                             'unless visualizing); the kinds of norm are added to the name of the default file '
                             f"(e.g. {output_kind_file(DEFAULT_OUTPUT_EXPLANATIONS, 'min')}), "
                             'and of the given file with more kinds')
    parser.add_argument('--visualize', nargs='?', const=True, metavar='<visualization_spec>',
                        help='visualize the extracted explanations by the visualization technique '
                             '(default: determined by the extraction technique, see below)')
    parser.add_argument('--output-visualization', metavar='<file>',
                        help="output the visualizations into the files with '_s<idx>' added to the name "
                             '(default: ' + ', '.join(f'{file} for {name}'
                                                      for name, file in DEFAULT_OUTPUT_VISUALIZATIONS.items()) + ')')
    parser.add_argument('--show', action='store_true', help='also show the visualization (only for one sample)')
    #+ verbose mode does not do anything yet, as in the engine
    parser.add_argument('-v', '--verbose', dest='verbosity', action='store_const', const=1, default=0,
                        help='run in verbose mode')
    parser.add_argument('-q', '--quiet', dest='verbosity', action='store_const', const=-1,
                        help='run in quiet mode: do not print the information to the standard output')
    parser.add_argument('--visualization-domains', metavar='<file>',
                        help='CSV file with the domains of the features in the real units (columns Min, Max, '
                             'optionally Var, Feature), only for the outputs of fspace and mathexpr')
    parser.add_argument('--model', metavar='<nn_model_fn>',
                        help='the classifier in the NNet format, for the decision regions of fspace')
    parser.add_argument('--network-float', choices=('float32', 'float64'),
                        help='the floating-point type of the executed network, in which --model is evaluated '
                             '(default: float32); the explanations are always interpreted in float64')
    #+ extend or replace by a CSV file with the classes, as for --visualization-domains
    parser.add_argument('--class-labels', metavar='<label>[,<label>]...',
                        help="labels of all the classes (default: from the header of the dataset separated by '|', "
                             "e.g. 'Low risk|High risk', otherwise the numbers of the classes)")
    parser.add_argument('--labels', metavar='<label>[,<label>]...',
                        help='labels of the explanations (default: from their paths without the common parts '
                             'and the default names, with the epsilon of a name ending with eps<percent>)')
    parser.add_argument('--colors', metavar='<color>[,<color>]...',
                        help='colors of the explanations, only for fspace: names or codes of matplotlib, or numbers '
                             'of the default colors from 1 (red, darkorange, green, blue, purple, cyan); an empty or '
                             'missing one is the next default color not given to another explanation')
    parser.add_argument('--line-styles', metavar='<style>[,<style>]...',
                        help='line styles of the explanations, only for fspace: solid, dashed, dotted, dashdot, or '
                             'their numbers from 1; an empty or missing one is solid')
    parser.add_argument('--markers', metavar='<marker>[,<marker>]...',
                        help='markers of the explanations at their vertices (hollow), only for fspace: codes of '
                             'matplotlib (e.g. o, ^, v, x); an empty or missing one is none')
    parser.add_argument('--samples-only', action='store_true',
                        help='visualize the samples and ignore the explanations (only for visualization techniques)')
    parser.add_argument('--exclude-samples', action='store_true',
                        help='do not visualize the samples together with the explanations (only for pixel and fspace)')
    return parser


def main(args):
    parser = make_parser()
    # As the other actions
    if not args:
        parser.print_help()
        return 0
    opts = parser.parse_intermixed_args(split_visualize_value(args))
    # The information to the standard output, unless quiet; the warnings and the errors are printed regardless
    info = print if opts.verbosity >= 0 else (lambda *args, **kwargs: None)
    # Without the value
    if opts.visualize == '':
        opts.visualize = True

    # The explanations are the arguments before the technique, they are optional
    #+ give the dataset explicitly by --dataset <dataset> instead of as the positional argument after the technique,
    # the positional arguments would then be just the explanations and the technique
    positional = opts.args
    n_explanations = next((k for k, arg in enumerate(positional)
                           if arg.split() and (arg.split()[0] in EXTRACTIONS or arg.split()[0] in VISUALIZATIONS)),
                          len(positional))
    explanations_files, positional = positional[:n_explanations], positional[n_explanations:]
    if not positional:
        raise Error('Missing the technique spec')
    technique_spec, *rest = positional
    if len(rest) > 1:
        raise Error(f'Unexpected arguments: {" ".join(rest[1:])}')
    dataset_file = rest[0] if rest else None

    name, params = parse_technique_spec(technique_spec)
    if name in EXTRACTIONS:
        extraction = (name, params)
        if opts.visualize is None:
            if opts.samples_only:
                raise Error('Option --samples-only requires a visualization technique (e.g. by --visualize)')
            visualization = None
        elif opts.visualize is True:
            visualization = (EXTRACTIONS[name], [])
        else:
            visualization = parse_technique_spec(opts.visualize)
            if visualization[0] not in VISUALIZATIONS:
                raise Error(f'Not a visualization technique: {visualization[0]}')
        if opts.samples_only:
            warn(f"Option --samples-only: the extraction technique '{name}' and the explanations are ignored, "
                 f"the samples are visualized by '{visualization[0]}'")
            if opts.output_explanations is not None:
                warn('Option --output-explanations is ignored with --samples-only')
    else:
        extraction = None
        visualization = (name, params)
        if opts.visualize is not None:
            if opts.visualize is not True and parse_technique_spec(opts.visualize) != visualization:
                raise Error(f"Option --visualize '{opts.visualize}' conflicts with the visualization technique "
                            f"'{technique_spec}'")
            warn('Option --visualize is redundant with a visualization technique')
        if opts.output_explanations is not None:
            warn('Option --output-explanations is ignored without an extraction technique')
    if visualization is None:
        for opt, value in [('--output-visualization', opts.output_visualization), ('--show', opts.show or None)]:
            if value is not None:
                warn(f'Option {opt} is ignored without a visualization')

    if extraction and extraction[0] not in ('norm', 'slice', 'diam'):
        raise Error(f"Interpretation technique '{extraction[0]}' is not implemented yet")
    fspace_visualization = visualization and visualization[0] == 'fspace'
    pixel_visualization = visualization and visualization[0] == 'pixel'
    mathexpr_visualization = visualization and visualization[0] == 'mathexpr'
    if pixel_visualization:
        from ..visualize import pixel
        visualization_config = pixel.Config(visualization[1])
    # Only the samples are visualized, also if the explanations are omitted
    use_samples_only = bool(visualization) and (opts.samples_only or (not extraction and not explanations_files))
    if pixel_visualization and extraction and extraction[0] != 'norm' and not use_samples_only:
        raise Error(f"Visualization pixel requires a point, not the result of '{extraction[0]}'")
    if fspace_visualization and extraction and extraction[0] == 'norm' and not use_samples_only:
        raise Error("Visualization fspace requires the result of 'slice' or 'diam', not of 'norm'")
    if opts.exclude_samples and not (pixel_visualization or fspace_visualization):
        warn('Option --exclude-samples is ignored without the visualizations pixel and fspace')
        opts.exclude_samples = False
    if opts.exclude_samples and use_samples_only:
        raise Error('Option --exclude-samples conflicts with visualizing only the samples')
    if pixel_visualization and visualization_config.center and (opts.exclude_samples or use_samples_only):
        warn("Parameter 'center' of pixel is ignored without visualizing both the samples and the explanations")
        visualization_config.center = False

    if len({Path(file).resolve() for file in explanations_files}) < len(explanations_files):
        raise Error('An explanations file is given more than once')
    multiple = len(explanations_files) > 1
    if multiple and not (fspace_visualization or pixel_visualization) and not use_samples_only:
        raise Error('Multiple explanations are supported only with the visualizations fspace and pixel')
    if multiple and opts.output_explanations is not None and not use_samples_only:
        raise Error('Option --output-explanations requires a single explanations file')
    if opts.labels is not None and not ((fspace_visualization or pixel_visualization) and not use_samples_only):
        warn('Option --labels is ignored without the visualizations fspace and pixel of explanations')
        opts.labels = None
    labels = opts.labels.split(',') if opts.labels else None
    if labels is not None and len(labels) != len(explanations_files):
        raise Error(f'The number of labels ({len(labels)}) does not match the number of explanations files '
                    f'({len(explanations_files)})')
    if labels is None:
        labels = default_labels(explanations_files, 'Explanation' if fspace_visualization else 'explanation')

    if not explanations_files and not use_samples_only:
        raise Error('Missing the explanations')
    if use_samples_only:
        explanations_files = []

    # All implemented techniques require the dataset
    #+ also allow a CSV with the domains of the features by --domains in case they are not normalized to [0,1]
    #+ then pixel visualizing an explanation will not require the dataset, only the number of features from the CSV
    if dataset_file is None:
        raise Error(f"Interpretation technique '{name}' requires the dataset")

    from ..dataset import Dataset
    dataset = Dataset(dataset_file) if dataset_file else None

    n_samples = len(dataset) if dataset else count_lines(explanations_files[0])
    for file in explanations_files:
        if dataset and count_lines(file) != n_samples:
            raise Error(f'The number of explanations ({count_lines(file)}) in {file} does not match the size '
                        f'of the dataset ({n_samples})')

    indices = parse_samples_spec(opts.samples, n_samples) if opts.samples else list(range(1, n_samples + 1))
    limiting_samples = opts.max_samples is not None and opts.max_samples < len(indices)
    if limiting_samples:
        indices = indices[:opts.max_samples]
    if opts.show and len(indices) > 1:
        raise Error('Option --show requires processing only one sample')

    if extraction:
        if extraction[0] == 'norm':
            from . import norm as extraction_module
            extraction_config = extraction_module.Config(extraction[1])
        else:
            if extraction[0] == 'slice':
                from . import slice as extraction_module
            else:
                from . import diam as extraction_module
            extraction_config = extraction_module.Config(extraction[1], dataset.n_features())

    if fspace_visualization:
        from ..visualize import fspace
        visualization_config = fspace.Config(visualization[1], dataset.n_features())
        if extraction:
            if visualization_config.var_indices is None:
                visualization_config.var_indices = extraction_config.var_indices
            elif visualization_config.var_indices != extraction_config.var_indices:
                raise Error(f"Visualization fspace must use the features of '{extraction[0]}'")
        elif visualization_config.var_indices is None:
            raise Error('Visualization fspace requires the parameter vars')

    if mathexpr_visualization:
        from ..visualize import mathexpr
        visualization_config = mathexpr.Config(visualization[1], dataset.n_features())
        if extraction and extraction[0] == 'norm' and len(extraction_config.kinds) > 1 and not use_samples_only:
            raise Error('Visualization mathexpr requires a single point, not more kinds of norm')
        # The features outside of a slice are removed
        if extraction and extraction[0] != 'norm' and visualization_config.var_indices is None:
            visualization_config.var_indices = extraction_config.var_indices

    domains = None
    if opts.visualization_domains is not None and not (fspace_visualization or mathexpr_visualization):
        warn('Option --visualization-domains is ignored without the visualizations fspace and mathexpr')
        opts.visualization_domains = None
    if opts.visualization_domains is not None:
        from ..domains import Domains
        domains = Domains(opts.visualization_domains, dataset)
        visualization_config.domains = domains
    if fspace_visualization:
        # The names from the dataset, unless given by the domains
        visualization_config.names = domains.names if domains else dataset.feature_names
    if not (fspace_visualization and not use_samples_only):
        if opts.colors is not None:
            warn('Option --colors is ignored without the visualization fspace of explanations')
        if opts.line_styles is not None:
            warn('Option --line-styles is ignored without the visualization fspace of explanations')
        if opts.markers is not None:
            warn('Option --markers is ignored without the visualization fspace of explanations')
    else:
        visualization_config.colors, visualization_config.line_styles, visualization_config.markers = fspace.styles(
            opts.colors, opts.line_styles, opts.markers, len(explanations_files), warn)

    if not fspace_visualization and opts.class_labels is not None:
        warn('Option --class-labels is ignored without the visualization fspace')
        opts.class_labels = None
    if not fspace_visualization and opts.model is not None:
        warn('Option --model is ignored without the visualization fspace')
        opts.model = None
    if opts.model is None and opts.network_float is not None:
        warn('Option --network-float is ignored without --model')
    model = None
    if opts.model is not None:
        if not dataset:
            raise Error('Option --model requires the dataset')
        from ..model import DEFAULT_NETWORK_FLOAT, Model
        model = Model(opts.model, opts.network_float or DEFAULT_NETWORK_FLOAT)
        if model.n_inputs() != dataset.n_features():
            raise Error(f'The number of the inputs of the model ({model.n_inputs()}) does not match the number '
                        f'of the features of the dataset ({dataset.n_features()})')
    if fspace_visualization:
        # All the classes: of the model, otherwise given by the header of the dataset, otherwise the expected ones
        n_expected_classes = int(dataset.labels.max()) + 1 if len(dataset) else 0
        if model:
            n_classes, of = model.n_classes(), 'the classes of the model'
        elif dataset.class_names is not None:
            n_classes, of = len(dataset.class_names), 'the names of the classes in the header of the dataset'
        else:
            n_classes, of = n_expected_classes, 'the expected classes of the dataset'
        n_all_classes = max(n_classes, n_expected_classes)
        if dataset.class_names is not None and len(dataset.class_names) < n_all_classes:
            raise Error(f'The number of the names of the classes in the header of the dataset '
                        f'({len(dataset.class_names)}) does not cover all the classes ({n_all_classes})')
        class_names = opts.class_labels.split(',') if opts.class_labels else dataset.class_names
        if class_names is not None and len(class_names) != n_classes:
            raise Error(f'The number of the labels of the classes ({len(class_names)}) does not match the number '
                        f'of {of} ({n_classes})')
        visualization_config.model = model
        visualization_config.class_names = class_names
        visualization_config.exclude_sample = opts.exclude_samples

    explanations_list = [read_explanations(file, indices) for file in explanations_files]
    # The single explanations file of the techniques other than fspace
    explanations = explanations_list[0] if explanations_list else None

    # Each kind of norm is written into its own file with the kind added to the name,
    # unless a single kind is written into the given file
    outputs_explanations = []
    if extraction and not use_samples_only and (opts.output_explanations or not visualization):
        output_explanations = opts.output_explanations or DEFAULT_OUTPUT_EXPLANATIONS
        kinds = extraction_config.kinds if extraction[0] == 'norm' else []
        if len(kinds) > 1 or (kinds and not opts.output_explanations):
            outputs_explanations = [output_kind_file(output_explanations, kind) for kind in kinds]
        else:
            outputs_explanations = [output_explanations]
        info(f'Writing explanations to: {", ".join(outputs_explanations)}')
    output_visualization = None
    if visualization:
        output_visualization = opts.output_visualization or DEFAULT_OUTPUT_VISUALIZATIONS[visualization[0]]
        if mathexpr_visualization:
            mathexpr.check_output(output_visualization)
        info(f'Writing visualizations to: {output_file(output_visualization, "<idx>")}')
    info()

    # Similar to the engine
    if dataset:
        info(f'Dataset size: {n_samples}')
        info(f'Number of variables: {dataset.n_features()}')
    else:
        info(f'Number of explanations: {n_samples}')
    if opts.samples:
        info(f'Selected samples: {opts.samples}')
    if limiting_samples:
        info(f'Limited number of samples: {opts.max_samples}')
    info('-' * 60)

    if pixel_visualization or fspace_visualization:
        import matplotlib
        if not opts.show:
            matplotlib.use('Agg')
    if pixel_visualization:
        # The titles of the points of each explanations file: its label, with the kinds of norm if extracted,
        # only the kinds for a single explanations file without the labels given
        point_titles = [[label] for label in labels]
        if extraction:
            kinds = extraction_config.kinds
            point_titles = ([kinds] if not multiple and opts.labels is None
                            else [[f'{label} {kind}' for kind in kinds] for label in labels])
    from . import formula

    selected = set(indices)
    outs = []
    n_nonconvex = 0
    try:
        # Line-buffered, so that each explanation is written as soon as it is computed
        outs = [open(file, 'w', buffering=1) for file in outputs_explanations]
        # The output contains an explanation for each sample, the samples not processed are invalid
        for idx in range(1, n_samples + 1):
            if idx not in selected:
                for out in outs:
                    out.write(INVALID_EXPLANATION + '\n')
                continue

            info(f'sample [{idx}/{n_samples}] ... ', end='', flush=True)

            invalid = [exps[idx] == INVALID_EXPLANATION for exps in explanations_list]
            if invalid and all(invalid):
                for out in outs:
                    out.write(INVALID_EXPLANATION + '\n')
                info(f'skipped ({INVALID_EXPLANATION})')
                continue

            # A non-convex explanation is skipped as invalid: the error happens before anything of the sample
            # is written or saved
            try:
                sample = dataset.get_sample(idx) if dataset else None

                # The titles of the steps of the sample: the kinds of norm, or the extractions of more explanations files
                steps = []
                if extraction and not use_samples_only:
                    if not multiple:
                        steps = extraction_config.kinds if extraction[0] == 'norm' else []
                    elif pixel_visualization:
                        steps = [t for titles, is_invalid in zip(point_titles, invalid) if not is_invalid for t in titles]
                    else:
                        steps = [label for label, is_invalid in zip(labels, invalid) if not is_invalid]

                def report_step(title):
                    # Only if there are more steps
                    if len(steps) > 1:
                        info(f'{title} ... ', end='', flush=True)

                # An extracted point or the sample, a segment, otherwise the constraints of an explanation
                point = None
                segment = None
                if extraction and not multiple and not use_samples_only:
                    result = extraction_module.interpret(explanations[idx], extraction_config, sample)
                    if extraction[0] == 'norm':
                        # The points of the kinds, a single one for mathexpr, each written as soon as it is computed
                        points = []
                        for i, p in enumerate(with_progress(result, steps, report_step)):
                            points.append(p)
                            # No outputs when only visualizing
                            if outs:
                                outs[i].write(formula.from_point(p) + '\n')
                        point = points[0]
                    elif extraction[0] == 'slice':
                        # The features outside of the slice are fixed to the sample
                        A, B = formula.fix(*result, extraction_module.fixed_values(extraction_config, sample))
                        for out in outs:
                            out.write(formula.from_constraints(A, B) + '\n')
                    else:
                        segment = result
                        A, B = formula.segment_constraints(*segment)
                        for out in outs:
                            out.write(formula.from_constraints(A, B) + '\n')
                elif use_samples_only:
                    point = sample
                elif mathexpr_visualization:
                    A, B = formula.parse(explanations[idx], dataset.n_features())

                # print(f'{idx}: norm {np.linalg.norm(point):.6g}')

                if pixel_visualization:
                    # The points of the explanations, the invalid ones are empty
                    panels = []
                    for i, (titles, exps, is_invalid) in enumerate(zip(point_titles, explanations_list, invalid)):
                        if is_invalid:
                            panels += [(f'{title} ({INVALID_EXPLANATION})', None) for title in titles]
                            continue
                        if extraction and multiple:
                            try:
                                file_points = list(with_progress(
                                    extraction_module.interpret(exps[idx], extraction_config, sample), titles,
                                    report_step))
                            except formula.NonConvexError as e:
                                # Skipped as invalid
                                warn(f'sample {idx}: {labels[i]}: {e}')
                                n_nonconvex += 1
                                invalid[i] = True
                                panels += [(f'{title} ({INVALID_EXPLANATION})', None) for title in titles]
                                continue
                        elif extraction:
                            file_points = points
                        else:
                            file_points = [formula.to_point(exps[idx], dataset.n_features())]
                        panels += zip(titles, file_points)
                    # None with only the samples
                    if invalid and all(invalid):
                        raise _NoValidExplanation
                    # The sample first, or in between the points
                    if not opts.exclude_samples:
                        panels.insert(len(panels) // 2 if visualization_config.center else 0, (f'sample {idx}', sample))
                    pixel.save(panels, output_file(output_visualization, idx), show=opts.show)
                elif fspace_visualization:
                    from . import region2d
                    from . import slice as slice_
                    # The label, the vertices of the slice of the explanation, the diameter, and whether it is invalid
                    series = []
                    for i, (label, exps, is_invalid) in enumerate(zip(labels, explanations_list, invalid)):
                        if is_invalid:
                            series.append((label, None, None, True))
                            continue
                        if extraction:
                            report_step(label)
                        try:
                            A2, B2 = slice_.interpret(exps[idx], visualization_config, sample)
                            vertices = region2d.vertices(A2[:, visualization_config.var_indices], B2)
                            diameter = None
                            if extraction and extraction[0] == 'diam':
                                diameter = segment if not multiple else extraction_module.interpret(
                                    exps[idx], extraction_config, sample)
                        except formula.NonConvexError as e:
                            # A single explanation is skipped with the whole sample
                            if not multiple:
                                raise
                            # Skipped as invalid
                            warn(f'sample {idx}: {label}: {e}')
                            n_nonconvex += 1
                            invalid[i] = True
                            series.append((label, None, None, True))
                            continue
                        series.append((label, vertices, diameter, False))
                    # None with only the samples
                    if invalid and all(invalid):
                        raise _NoValidExplanation
                    fspace.save(series, sample, visualization_config, output_file(output_visualization, idx),
                                title=fspace.caption(idx, dataset.labels[idx - 1], sample, visualization_config),
                                show=opts.show)
                elif mathexpr_visualization:
                    if point is not None:
                        expr = mathexpr.expression(point, point, visualization_config)
                    elif visualization_config.param:
                        if segment is None:
                            segment = mathexpr.segment_endpoints(A, B)
                        expr = mathexpr.parametric_expression(*segment, visualization_config)
                    else:
                        expr = mathexpr.explicit_expression(A, B, visualization_config)
                    mathexpr.save(expr, output_file(output_visualization, idx), show=opts.show)

                invalid_labels = [label for label, is_invalid in zip(labels, invalid) if is_invalid]
                info(f'done ({INVALID_EXPLANATION}: {", ".join(invalid_labels)})' if invalid_labels else 'done')
            except formula.NonConvexError as e:
                for out in outs:
                    out.write(INVALID_EXPLANATION + '\n')
                info('skipped (not convex)', flush=True)
                warn(f'sample {idx}: {e}')
                n_nonconvex += 1
            except _NoValidExplanation:
                info('skipped (none convex or valid)', flush=True)
    finally:
        for out in outs:
            out.close()

    if n_nonconvex:
        warn(f'Skipped {n_nonconvex} non-convex explanations')
    info('\nDone.')

    return 0
