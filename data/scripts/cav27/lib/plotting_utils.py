import contextlib
import os
import re
import tempfile

import matplotlib.colors
import numpy as np
import pandas as pd


@contextlib.contextmanager
def new_file(path):
    # Writes path via a new file (yields its name) that then replaces it: rewriting the file in place may leave
    # the tail of its older, longer version (seen on CSCS, whose /users and $SCRATCH are VAST over NFS)
    directory, name = os.path.split(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix=name + '.', dir=directory)
    os.close(fd)
    # mkstemp makes it 0600; the permissions of a new file instead
    umask = os.umask(0)
    os.umask(umask)
    os.chmod(tmp, 0o666 & ~umask)
    try:
        yield tmp
    except BaseException:
        os.remove(tmp)
        raise
    os.replace(tmp, path)

# The labels of the Itp algorithms and of the epsilons
alg_mapping = {
    'weaker': r'$\mathtt{weaker}$',
    'weak': r'$\mathtt{weak}$',
    'mid': r'$\mathtt{mid}$',
    'strong': r'$\mathtt{strong}$',
    'stronger': r'$\mathtt{stronger}$',
    'e=1': r'$\varepsilon=100\%$',
    'e=0.25': r'$\varepsilon=25\%$',
    'e=0.05': r'$\varepsilon=5\%$',
}


def rename_algorithm(algorithm):
    if algorithm.startswith(' '):
        algorithm = algorithm[1:]
    return alg_mapping.get(algorithm, algorithm)


def rename_method_algorithm(method, algorithm, epsilon='100%'):
    # E.g. 'Fix-all (weak)', with the epsilon if any (see epsilon_label_suffix): 'Fix-all (weak, ε=25%)'
    epsilon = '' if epsilon == '100%' else ', ' + rename_algorithm(epsilon_keys.get(epsilon, epsilon))
    return method + ' (' + rename_algorithm(algorithm) + epsilon + ')'

# def rename_alg(algorithm):
#     print(algorithm)
#     if algorithm.startswith(' '):
#         algorithm = algorithm[1:]
#     alg_mapping = {
#         'weaker': r'$\mathtt{weaker}$',
#         'weak': r'$\mathtt{weak}$',
#         'mid': r'$\mathtt{mid}$',
#         'strong': r'$\mathtt{strong}$',
#         'stronger': r'$\mathtt{stronger}$',
#         'e=1': r'$\epsilon=100\%$',
#         'e=0.05': r'$\epsilon=5\%$',
#         'e=0.005': r'$\epsilon=0.5\%$',
#     }
#     try:
#         ret_val = alg_mapping[algorithm]
#     except KeyError:
#         ret_val = algorithm
#     print(ret_val)
#     return ret_val

def rename_methods(df):
    method_mapping = {
        'naive': 'Direct',
        'fix-all': 'Fix-all',
        'prefer-all': 'Guide-all',
        'guide-all': 'Guide-all',
        'fix-guided': 'Hybrid',
        'hybrid': 'Hybrid',
        'verix incomplete random': 'VeriX - IR',
        'verix complete sensitivity': 'VeriX - CS'
    }
    df['Method'] = df['Method'].map(method_mapping)
    return df


def rename_single_methods(m):
    m = m.lower()
    method_mapping = {
        'naive': 'Direct',
        'fix-all': 'Fix-all',
        'prefer-all': 'Guide-all',
        'guide-all': 'Guide-all',
        'fix-guided': 'Hybrid',
        'hybrid': 'Hybrid',
        'verix incomplete random': 'VeriX - IR',
        'verix complete sensitivity': 'VeriX - CS'
    }

    return method_mapping[m]


def rename_itp(df):
    exp_itp_keys = {
        'itp_aweaker_bstrong': r'weaker',
        'itp_aweak_bstrong': r'weak',
        'itp_afactor_0.5_bstrong': r'mid',
        'itp_astrong_bstrong': r'strong',
        'itp_astronger_bstrong': r'stronger',
    }
    # newer stats prefix the itp name with the method, e.g. 'fix-all/itp_aweak_bstrong'
    df['Experiment Name'] = df['Experiment Name'].str.split('/').str[-1].map(exp_itp_keys)
    order = ['weaker', 'weak', 'mid', 'strong', 'stronger']
    df['Experiment Name'] = pd.Categorical(df['Experiment Name'], categories=order, ordered=True)
    df = df.sort_values(by=['Experiment Name', 'Model Size'])
    return df

def split_epsilon(df):
    # The experiments within the box around the sample of older runs have the suffix _eps<percent>, e.g.
    # 'fix-all/itp_aweak_bstrong_eps25': moves it into the column 'Epsilon' (e.g. '25%'; '100%' without the box)
    eps = df['Experiment Name'].str.extract(r'_eps([0-9.]+)$')[0]
    df['Epsilon'] = (eps + '%').fillna('100%')
    df['Experiment Name'] = df['Experiment Name'].str.replace(r'_eps[0-9.]+$', '', regex=True)
    return df


plot_colors = {'Naive': 'blue', 'Direct': 'blue', 'Fix-all': 'red', 'Guide-all': 'green', 'Hybrid': 'orange', rename_single_methods('VeriX Incomplete Random'): 'red', rename_single_methods( 'VeriX Complete Sensitivity'): 'red'}

def rename_task_name(task):
    task = task.lower()
    task = task.replace(' ', '_')
    task_mapping = {
        'cifar_200': 'CIFAR10 ',
        'cifar': 'CIFAR10',
        'gtsrb_200': 'GTSRB',
        'gtsrb': 'GTSRB',
        'mnist_200': 'MNIST',
        'mnist': 'MNIST',
        'heart_attack_200': 'Heart attack risk',
        'heart_attack': 'Heart attack risk',
        'obesity_200': 'Obesity',
        'obesity': 'Obesity',
        'adult_200': 'Adult income',
        'adult': 'Adult income',
    }
    return task_mapping.get(task, task)


# Plot titles of the CNN model families (cnn_bench): narrow (N*) or wide, and how the feature maps are downsampled
cnn_family_titles = {
    'S': 'Stride-2 downsampling (S)',
    'AB': 'Average pooling (AB)',
    'NS': 'Narrow, stride-2 downsampling (NS)',
    'NAB': 'Narrow, average pooling (NAB)',
}


def cnn_family_title(family):
    return cnn_family_titles.get(family, family)


# Only these model depths (number of hidden layers) of the FC model families are plotted
tabular_depths = [1, 2, 3, 4, 6, 8]
image_depths = [1, 2, 4, 8, 12, 18, 24, 30]
_depths_by_task = {'heart_attack': tabular_depths, 'obesity': tabular_depths, 'adult': tabular_depths,
                   'mnist': image_depths, 'cifar': image_depths, 'gtsrb': image_depths}


def shown_depths(task):
    # Accepts task names with a family suffix too, e.g. 'cifar_200'
    task = task.lower().replace(' ', '_').removesuffix('_200')
    return _depths_by_task[task]


# Timeout per sample [s] of each task (use_stats_timeouts replaces them with those of the stats)
timeouts = {'heart_attack': 300, 'obesity': 300, 'adult': 300, 'mnist': 600, 'cifar': 600, 'gtsrb': 840}


def draw_timeout_lines(ax, task):
    # Horizontal reference line of a PAR-2 plot at the timeout per sample, labeled at the right end. Its color is
    # not used by any method (plot_colors, tool_colors), and it is drawn over the data to stay visible.
    # Call it after setting the y-limits: a timeout above the shown range is not drawn.
    timeout = timeouts[task.lower().replace(' ', '_').removesuffix('_200')]
    if timeout > ax.get_ylim()[1]:
        return
    ax.axhline(timeout, color='teal', linestyle='-.', linewidth=1.5, zorder=3)
    ax.text(0.99, timeout, f'timeout ({timeout:g} s)', transform=ax.get_yaxis_transform(), ha='right', va='bottom',
            color='teal', fontsize=tick_fs - 2, zorder=4, bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1))



def draw_model_names(ax, model_x):
    # Model names once, on a top x-axis at each model's #ReLUs (the bottom axis keeps the numeric scale).
    # model_x: (name, #ReLUs) pairs
    model_x = sorted(model_x, key=lambda m: m[1])
    top = ax.secondary_xaxis('top')
    top.set_xticks([x for _, x in model_x])
    top.set_xticklabels([m for m, _ in model_x], fontsize=tick_fs - 2, rotation=45, ha='left', rotation_mode='anchor')


# Common line format of all plots, and of the interpretation figures (lib/interpret_variants.sh). Lines are colored by
# method (plot_colors; the other tools: tool_colors), slightly shaded by the epsilon (epsilon_shades), and without an
# epsilon (ours) by the Itp algorithm (itp_shades); see shaded. Their style tells apart the epsilons, the same for
# ours and the tools (epsilon_linestyles), and without an epsilon the Itp algorithms of ours, as the epsilons from
# solid for the weak one (the largest explanations, as solid for the largest epsilon) to more broken for the stronger
# ones (itp_linestyles).
# Markers are hollow and tell apart the Itp algorithms when a plot shows several of them, otherwise the methods
# (of the tools: tool_markers).
line_width = 1.5
marker_size = 8
method_markers = {'Direct': 'd', 'Guide-all': '^', 'Fix-all': 'v', 'Hybrid': 'x'}
itp_markers = {'weaker': 'd', 'weak': '^', 'mid': 'v', 'strong': 'x', 'stronger': 'o'}
epsilon_linestyles = {'100%': '-', '25%': '--', '5%': ':'}
# The shades of the color by the epsilon and by the Itp algorithm: the share of white (+) or black (-) mixed in; of
# the largest epsilon and of weak (of the main results) the color itself
epsilon_shades = {'100%': 0, '25%': -0.12, '5%': -0.24}
itp_linestyles = {'weaker': (0, (6, 2, 1, 2, 1, 2)), 'weak': '-', 'mid': '--', 'strong': ':', 'stronger': '-.'}
itp_shades = {'weaker': 0.25, 'weak': 0, 'mid': -0.12, 'strong': -0.24, 'stronger': -0.36}
# The other tools, by their variant in runme.sh: VeriX+ (verix) and CORA (cora)
tool_colors = {'verix': 'purple', 'cora': 'saddlebrown'}
tool_markers = {'verix': 'o', 'cora': 's'}
# The epsilons of the tools (and of ours), as in the CSVs, in the order of the legend
epsilon_order = ['100%', '25%', '5%']
epsilon_keys = {'100%': 'e=1', '25%': 'e=0.25', '5%': 'e=0.05'}


def epsilon_label_suffix(epsilon):
    # The epsilon in the legend, e.g. 'CORA (ε=25%)' as in the interpretation figures; not 100%: it restricts nothing
    return '' if epsilon == '100%' else ' (' + rename_algorithm(epsilon_keys.get(epsilon, epsilon)) + ')'


def shaded(color, share):
    # The color with the share of white (+) or black (-) mixed in (see epsilon_shades, itp_shades)
    rgb = np.array(matplotlib.colors.to_rgb(color))
    return tuple(rgb + share * (1 - rgb) if share > 0 else rgb * (1 + share))


def our_line_style(method, algorithm, several_itps, epsilon=None):
    marker = itp_markers.get(algorithm, 'o') if several_itps else method_markers.get(method, 'o')
    color = plot_colors.get(method, 'black')
    if epsilon not in (None, '100%'):
        color, linestyle = shaded(color, epsilon_shades[epsilon]), epsilon_linestyles[epsilon]
    else:
        color, linestyle = shaded(color, itp_shades.get(algorithm, 0)), itp_linestyles.get(algorithm, '-')
    return dict(color=color, marker=marker, markerfacecolor='none', markersize=marker_size, linestyle=linestyle,
                linewidth=line_width)


def tool_line_style(tool, epsilon):
    return dict(color=shaded(tool_colors[tool], epsilon_shades.get(epsilon, 0)), marker=tool_markers[tool],
                markerfacecolor='none', markersize=marker_size, linestyle=epsilon_linestyles.get(epsilon, '-'),
                linewidth=line_width)


# Font sizes
label_fs = 20
title_fs = 20
tick_fs = 14
legend_fs = 14


def read_stats(stats_file, task, cnn=False):
    # Parses the stats file of one task (of `runme.sh collect-stats`, all model widths) into a DataFrame with the
    # columns of the CSV tables of plot_fc_stats.py, and the set of the timeouts per sample [s] it states.
    # With cnn, the stats file is that of the CNN models (<task>_cnn.txt, of plot_cnn_stats.py): their names,
    # e.g. NAB1, are in 'Model Size', and there is no 'Width' column.
    # Initialize a list to store table rows
    rows = []

    # Regular expression to match table rows
    # NOTE: new column "size [MB]" was added to the table; in the current output it appears after '#terms' and before '#checks'.
    # The regex captures the experiment name plus 10 numeric/text fields in the order shown in the table.
    table_row_pattern = re.compile(
        r'^\s*(\S.*?)\s+\|\s+([\d.X%]+)\s+\|\s+([\d.X%]+)\s+\|\s+([\d.X%]+)\s+\|\s+([\d.X]+)\s+\|\s+([\d.X]+)\s+\|\s+([\d.X]+)\s+\|\s+([\d.X%]+)\s+\|\s+([\d.X]+)\s+\|\s+([\d.X]+)')

    # The timeout per sample of the mode, as written by collect_stats.sh
    timeout_pattern = re.compile(r'^Timeout per sample \[s\]: *([0-9.]+)')
    task_timeouts = set()

    # The captured order (after Experiment/Width/Model/Method) is:
    # Experiment Name, %Features, %Fixed, %Dimension, #Terms, Size [MB], #Checks, %Completed, Time [s], PAR-2
    columns = ['Experiment', 'Width', 'Model Size', 'Method', 'Experiment Name', '%Features', '%Fixed', '%Dimension',
               '#Terms', 'Size [MB]', '#Checks', '%Completed', 'Time [s]', 'PAR-2']
    if cnn:
        columns.remove('Width')

    # Read the file and process it
    with open(stats_file, 'r') as file:
        current_experiment = None
        if cnn:
            # e.g. 'mnist NAB1 hybrid'
            header_pattern = re.compile(rf'^{re.escape(task)}\s+[A-Za-z]+\d+\s+\S+$')
        else:
            header_pattern = re.compile(rf'^{re.escape(task)}\s+\d+x\d+\s+\S+')
        for line in file:
            line = line.strip()
            if timeout_pattern.match(line):
                task_timeouts.add(float(timeout_pattern.match(line).group(1)))
            elif header_pattern.match(line):  # Experiment name, e.g. 'loan 50x4 fix-all'
                current_experiment = line
                parts = current_experiment.split()
                if cnn:
                    model_cols = [parts[1]]
                else:
                    model_cols = parts[1].split('x')  # e.g. 50x4 -> width 50, 4 hidden layers
                method = parts[-1]  # Extract the last word
            elif current_experiment and table_row_pattern.match(line):  # Match table rows
                match = table_row_pattern.match(line)
                # Extract row data
                row = [current_experiment] + model_cols + [method] + list(match.groups())
                # Check if `%completed` is not `X`
                if row[columns.index('%Completed')] != 'X':
                    # Replace `X` with NaN for other columns
                    row = [np.nan if value == 'X' else value for value in row]
                    rows.append(row)

    # Create a DataFrame from the rows
    df = pd.DataFrame(rows, columns=columns)
    # Some stats files contain the same experiment blocks more than once
    df = df.drop_duplicates(subset=[c for c in ['Width', 'Model Size', 'Method', 'Experiment Name'] if c in columns],
                            keep='first')

    percent_columns = ['%Features', '%Fixed', '%Dimension', '%Completed']
    for col in percent_columns:
        if col in df.columns:
            # A column of only 'X' (NaN, e.g. %Fixed of the non-interval explanations) has no strings
            df[col] = pd.to_numeric(df[col].astype(str).str.replace('%', '', regex=False), errors='coerce')

    # Convert other numeric columns to appropriate types (include new 'Size [MB]')
    numeric_columns = ['#Terms', '#Checks', 'Size [MB]', 'Time [s]', 'PAR-2']
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    return df, task_timeouts


def use_stats_timeouts(task, task_timeouts):
    # The timeouts of the modes differ (see modes.sh), so use those of the stats (of read_stats) instead of the
    # defaults in timeouts; draw_timeout_lines and the y-limits of the plotting scripts read the same dictionary
    if task_timeouts:
        if len(task_timeouts) > 1:
            print(f'WARNING: {task} has several timeouts per sample: {sorted(task_timeouts)}; using the largest one')
        timeouts[task] = max(task_timeouts)
