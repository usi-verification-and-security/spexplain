# Plots of the CNN (ONNX) stats files of one runme.sh mode, i.e. of `runme.sh collect-stats <mode>`.
# USAGE: plot_cnn_stats.py <stats_dir> [<output_dir>]
#   <stats_dir>   directory with the <task>_cnn.txt stats files, e.g. stats/short
#   <output_dir>  directory for the CSV tables of the stats and the PDF plots (default: <stats_dir>),
#                 named performance-plots_<task>_cnn.csv and performance-plots_<plot>.pdf
# One plot per CNN model family, PAR-2 over the #ReLUs of the models (from data/models/<task>/cnn/manifest.csv).
# With the other tools that run on the CNN models (runme.sh SOTA_CNN_TOOLS: CORA), at every epsilon, from their CSVs
# in <output_dir> (of runme.sh write_tool_csvs): performance-plots_<task>_cnn_<tool>.csv, with the columns
# Algorithm, epsilon, model (e.g. NS1), PAR2.
# Tasks without a stats file (nor results of the tools) and families without results are left out.
import os
import re
import shutil
import sys
import numpy as np

import pandas as pd
import matplotlib.pyplot as plt
from plotting_utils import *
import matplotlib as mpl

if len(sys.argv) not in (2, 3):
    sys.exit(f'USAGE: {sys.argv[0]} <stats_dir> [<output_dir>]')
stats_dir = os.path.abspath(sys.argv[1])
output_dir = os.path.abspath(sys.argv[2]) if len(sys.argv) == 3 else stats_dir
os.makedirs(output_dir, exist_ok=True)
# Prefix of the names of the CSV and PDF files
output_prefix = 'fig-9_CNN_performance-plots_'

# Full LaTeX rendering needs a LaTeX installation; without one, Matplotlib's mathtext is used
use_tex = shutil.which('latex') is not None

# Keep text rendering consistent across scripts:
mpl.rcParams.update({
    'text.usetex': use_tex,
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans'],
    'font.size': 11,
})

here = os.path.dirname(os.path.abspath(__file__))
tasks = ['mnist', 'cifar', 'gtsrb']


def ylim(task):
    # Upper y-limit (PAR-2, s) of a subplot: 5 s above 2 * timeout, so that the timed-out points stay visible
    return 2 * timeouts[task] + 5


plot_case = 'PAR-2'  # Options: 'Size [MB]', 'Time', 'PAR-2', 'completed', 'terms'

# Which Itp algorithms to show: any of 'weaker', 'weak', 'mid', 'strong', 'stronger'
shown_itp = ['weak']

# Model groups: each group gets its own plot. Within a group, models are ordered by prefix
# (in the listed order), then by number, e.g. NP1, NP2, ..., P1, P2, ...
model_groups = {
    'avg-pool': ['AB'],
    # 'narrow-avg-pool': ['NA'],
    'narrow-avg-pool': ['NAB'],
    'stride2': ['S'],
    'narrow-stride2': ['NS'],
    # 'max-pool': ['NP', 'P'],
}


# Number of ReLU neurons per model, read from each task's cnn manifest (differs per dataset)
models_dir = os.path.join(here, '..', '..', '..', 'models')


def read_relu_counts(task):
    manifest = pd.read_csv(os.path.join(models_dir, task, 'cnn', 'manifest.csv'))
    return dict(zip(manifest['id'], manifest['relu_neurons']))


def model_prefix(model):
    return re.match(r'^[A-Za-z]+', model).group(0)


# The tools: tool -> its name (as plot_compare_with_sota.py), in the order of the legend
tools = {'verix': 'VeriX+', 'cora': 'CORA'}


def read_tool(task, tool):
    path = os.path.join(output_dir, f'{output_prefix}{task}_cnn_{tool}.csv')
    if not os.path.exists(path):
        return None
    data = pd.read_csv(path)
    data['PAR2'] = pd.to_numeric(data['PAR2'], errors='coerce')
    data['_eps_rank'] = data['epsilon'].map({e: i for i, e in enumerate(epsilon_order)})
    return data if len(data) else None


def read_task(task):
    input_file = os.path.join(stats_dir, f'{task}_cnn.txt')
    output_file = os.path.join(output_dir, f'{output_prefix}{task}_cnn.csv')
    if not os.path.exists(input_file):
        print(f'No CNN stats of {task}: {input_file}')
        return None
    df, task_timeouts = read_stats(input_file, task, cnn=True)

    with new_file(output_file) as tmp:
        df.to_csv(tmp, index=False)
    print(f"CSV file saved to {output_file}")

    # ylim and draw_timeout_lines read the timeouts of the stats
    use_stats_timeouts(task, task_timeouts)

    data = pd.read_csv(output_file)
    data = rename_methods(data)
    data = rename_itp(data)
    data['terms'] = data['#Terms']
    data['completed'] = data['%Completed']
    data['Time'] = data['Time [s]']
    return data


task_data = {task: data for task in tasks if (data := read_task(task)) is not None}
tool_data = {task: {tool: data for tool in tools if (data := read_tool(task, tool)) is not None} for task in tasks}
relu_counts = {task: read_relu_counts(task) for task in tasks if task in task_data or tool_data[task]}
method_order = [rename_single_methods('naive'), 'Guide-all', 'Fix-all', 'Hybrid']
rank = {m: i for i, m in enumerate(method_order)}

for group_name, prefixes in model_groups.items():
    # Only the tasks with results for the models of the group (of ours or of a tool)
    shown_tasks = [t for t in tasks
                   if (t in task_data and task_data[t]['Model Size'].map(model_prefix).isin(prefixes).any())
                   or any(d['model'].map(model_prefix).isin(prefixes).any() for d in tool_data[t].values())]
    if not shown_tasks:
        print(f'Skipping {group_name}: no results')
        continue

    fig, axes = plt.subplots(1, len(tasks), figsize=(6 * len(tasks), 6))
    axes = np.atleast_1d(axes)
    print(f'Plotting {group_name}')

    for ax, task in zip(axes, tasks):
        # A task without results keeps its place in the row, but empty
        if task not in shown_tasks:
            ax.set_visible(False)
            continue

        data = task_data[task] if task in task_data else pd.DataFrame(columns=['Model Size', 'Method', 'Experiment Name'])
        data = data[data['Model Size'].map(model_prefix).isin(prefixes) & data['Experiment Name'].isin(shown_itp)].copy()

        # x-axis is the number of ReLU neurons of the model
        data['x'] = data['Model Size'].map(relu_counts[task])
        missing = sorted(data.loc[data['x'].isna(), 'Model Size'].unique())
        if missing:
            print(f"Warning: no relu_neurons in {task} manifest for {missing}, skipping them")
            data = data.dropna(subset=['x'])

        data['_method_rank'] = data['Method'].map(rank).fillna(len(method_order)).astype(int)
        data = data.sort_values(by=['_method_rank', 'Method', 'Experiment Name', 'x'])

        for (method, algorithm), group in data.groupby(['Method', 'Experiment Name'], sort=False, observed=True):
            ax.plot(group['x'], group[plot_case], label=rename_method_algorithm(method, algorithm),
                    **our_line_style(method, algorithm, len(shown_itp) > 1))

        # The tools, PAR-2 only (their CSVs have no other columns)
        model_x = data.drop_duplicates('Model Size')[['Model Size', 'x']].values.tolist()
        for tool, tdata in tool_data[task].items():
            if plot_case != 'PAR-2':
                break
            tdata = tdata[tdata['model'].map(model_prefix).isin(prefixes)].copy()
            tdata['x'] = tdata['model'].map(relu_counts[task])
            tdata = tdata.dropna(subset=['x']).sort_values(by=['_eps_rank', 'x'])
            for epsilon, group in tdata.groupby('epsilon', sort=False):
                ax.plot(group['x'], group['PAR2'], label=tools[tool] + epsilon_label_suffix(epsilon),
                        **tool_line_style(tool, epsilon))
            model_x += [[m, x] for m, x in tdata.drop_duplicates('model')[['model', 'x']].values.tolist()
                        if m not in {m0 for m0, _ in model_x}]

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_xlabel(r'\#ReLUs' if use_tex else '#ReLUs', fontsize=label_fs)
        ax.set_ylabel('Average PAR-2 (s)' if plot_case == 'PAR-2' else plot_case, fontsize=label_fs)
        ax.set_title(f'{rename_task_name(task)}', fontsize=title_fs)
        ax.tick_params(axis='both', which='major', labelsize=tick_fs)
        # Model names once, on a top x-axis at each model's #ReLUs
        draw_model_names(ax, [tuple(mx) for mx in model_x])
        if plot_case == 'PAR-2':
            ax.set_ylim(0, ylim(task))
            draw_timeout_lines(ax, task)
        ax.grid(True)

    # Collect legend entries from all subplots (some methods may be missing on some tasks)
    legend_entries = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            legend_entries.setdefault(label, handle)

    # With the epsilons of the other tools, as in plot_compare_with_sota.py
    with_tools = any(label.startswith(name) for label in legend_entries for name in tools.values())
    fig.legend(
        legend_entries.values(),
        legend_entries.keys(),
        title='Method (' + r'$\mathit{Itp}$ Algorithm' + (r' / $\varepsilon$' if with_tools else '') + ')',
        loc='upper center',
        title_fontsize=legend_fs + 2,
        bbox_to_anchor=(0.5, 0.0),
        ncol=4,
        columnspacing=0.8,
        fontsize=legend_fs,
        frameon=False
    )
    fig.suptitle(cnn_family_title(prefixes[0]) if len(prefixes) == 1 else group_name, fontsize=title_fs + 2)

    plt.tight_layout()
    plot_name = os.path.join(output_dir, f'{output_prefix}{plot_case}_{group_name}.pdf')
    with new_file(plot_name) as tmp:
        plt.savefig(tmp, format='pdf', bbox_inches='tight')
    print(f"Saved runtime comparison plot to {plot_name}")

# plt.show()
