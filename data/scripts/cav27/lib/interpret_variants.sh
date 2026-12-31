#!/usr/bin/env bash
## Fig. 6: slices of the explanations of heart_attack and adult with one hidden layer, from the results of the mode,
## of three kinds per sample: fig-6_ours_*: ours only, all the variants (fix-all, hybrid, guide-all, naive);
## fig-6_itp_*: fix-all with the interpolation algorithms (of EXPERIMENTS_SPEC, see runme.sh, but
## FIG6_EXCLUDED_EXPERIMENTS in modes.sh);
## fig-6_sota_*: fix-all (as SpExplAIn) and the other tools, VeriX-plus and CORA (of runme.sh run-verix-plus and
## run-cora) at every epsilon (EPSILON_PERCENTS in modes.sh)
## USAGE: bash lib/interpret_variants.sh [<mode>]   (default: smoke)
## The figures go to data/output/cav27/<mode>/

SCRIPT=$(realpath "$0")
CAV_DIR=$(dirname "$(dirname "$SCRIPT")")
export SCRIPTS_DIR=$(dirname "$CAV_DIR")
export DATA_DIR=$(dirname "$SCRIPTS_DIR")
export EXPLANATION_DIR="$DATA_DIR/explanations"

export ROOT_DIR=$(dirname "$DATA_DIR")
export SPEXPLAIN="$ROOT_DIR/spexplain"
## spexplain interpret needs matplotlib and numpy
PYTHON=${PYTHON:-$ROOT_DIR/venv/bin/python}

MODE=${1:-smoke}
source "$CAV_DIR/lib/modes.sh"
## The experiments of runme.sh (EXPERIMENTS_SPEC, as exported by it)
source "$SCRIPTS_DIR/lib/experiments"
read_experiments_spec "${EXPERIMENTS_SPEC:-cav27}" || exit $?

export OUTPUT_DIR="$DATA_DIR/output/cav27/$MODE"

mkdir -p "$OUTPUT_DIR" >/dev/null || exit $?

width=50
l=1

## The kinds of the figures: ours (all the variants), itp (fix-all with all the interpolation algorithms) and sota
## (fix-all and the other tools); the variants of ours of each kind, their experiments (default: strategy), and the
## other tools (their variants, with their names in the legend)
KINDS=(ours itp sota)
declare -A KIND_VARIANTS=(
    [ours]='fix-all hybrid guide-all naive'
    [itp]='fix-all'
    [sota]='fix-all'
)
declare -A KIND_EXPERIMENTS=(
    [itp]="$(for e in ${EXPERIMENT_NAMES[@]}; do
        [[ " ${FIG6_EXCLUDED_EXPERIMENTS[*]} " == *" $e "* ]] || printf "%s " $e
    done)"
)
## The names of the variants of ours in the legend of a kind (default: the name in all the plots, see LABELS)
declare -A KIND_VARIANT_LABELS=(
    [sota,fix-all]=SpExplAIn
)
declare -A KIND_TOOLS=(
    [ours]=''
    [itp]=''
    [sota]='verix cora'
)
declare -A TOOL_LABELS=([verix]=VeriX+ [cora]=CORA)
strategy=itp_aweak_bstrong

## The names and the colors of the variants of ours, the colors of the tools shaded by the epsilons (COLORS of
## <tool>,<percent>), and the line styles of the epsilons, the same as in all the plots (plotting_utils.py:
## rename_single_methods, plot_colors, tool_colors, shaded, epsilon_shades, epsilon_linestyles); ours without an
## epsilon are solid. Of a variant with more experiments (LABELS, COLORS,
## LINE_STYLES and MARKERS of <variant>,<experiment>), as in the plots, the names of its interpolation algorithms
## (rename_itp, rename_method_algorithm), in their order, and their shades of its color, line styles and markers
## (itp_shades, itp_linestyles, itp_markers)
declare -A LABELS COLORS LINE_STYLES MARKERS
declare -A EXPERIMENTS
## The kinds with more experiments: <kind> <variants> <experiments> (separated by commas)
kinds_experiments=()
for kind in ${!KIND_EXPERIMENTS[@]}; do
    kinds_experiments+=($kind $(v=(${KIND_VARIANTS[$kind]}); IFS=,; printf %s "${v[*]}") \
        $(e=(${KIND_EXPERIMENTS[$kind]}); IFS=,; printf %s "${e[*]}"))
done
eval "$("$PYTHON" - "$CAV_DIR/lib" ${KIND_VARIANTS[@]} -- ${KIND_TOOLS[@]} -- ${kinds_experiments[@]} <<'EOF'
import shlex, sys
sys.path.insert(0, sys.argv[1])
import matplotlib.colors
import pandas as pd
import plotting_utils as u
args = sys.argv[2:]
i, j = args.index('--'), len(args) - 1 - args[::-1].index('--')
ours, tools, kinds = set(args[:i]), set(args[i + 1:j]), args[j + 1:]
names = {'-': 'solid', '--': 'dashed', ':': 'dotted', '-.': 'dashdot'}
for variant in ours:
    print(f'LABELS[{variant}]={u.rename_single_methods(variant)}')
    print(f'COLORS[{variant}]={u.plot_colors[u.rename_single_methods(variant)]}')
for tool in tools:
    for epsilon, share in u.epsilon_shades.items():
        print(f'COLORS[{tool},{epsilon.rstrip("%")}]={matplotlib.colors.to_hex(u.shaded(u.tool_colors[tool], share))}')
for epsilon, style in u.epsilon_linestyles.items():
    print(f'LINE_STYLES[{epsilon.rstrip("%")}]={names[style]}')
for kind, variants, experiments in zip(kinds[::3], kinds[1::3], kinds[2::3]):
    # The interpolation algorithms, in their order in the plots
    itps = u.rename_itp(pd.DataFrame({'Experiment Name': experiments.split(','), 'Model Size': 0,
                                      'Experiment': experiments.split(',')})).dropna(subset=['Experiment Name'])
    for variant in variants.split(','):
        method = u.rename_single_methods(variant)
        for experiment, itp in zip(itps['Experiment'], itps['Experiment Name']):
            color = matplotlib.colors.to_hex(u.shaded(u.plot_colors[method], u.itp_shades[itp]))
            print(f'LABELS[{variant},{experiment}]={shlex.quote(u.rename_method_algorithm(method, itp))}')
            print(f'COLORS[{variant},{experiment}]={color}')
            # Only the named styles (not e.g. of weaker, not in the figures)
            print(f'LINE_STYLES[{variant},{experiment}]={names[u.itp_linestyles[itp]]}')
            print(f'MARKERS[{variant},{experiment}]={shlex.quote(u.itp_markers[itp])}')
    if itps.empty:
        sys.exit(f'No interpolation algorithms of the kind {kind}: {experiments}')
    print(f'EXPERIMENTS[{kind}]={shlex.quote(" ".join(itps["Experiment"]))}')
EOF
)" || exit $?

## '<model_base> <sample> <var1> <var2>', the samples are those of the original s100 dataset (from 1);
## mode_sample gives their index in the mode's dataset
PICKS=(
    ## s97 in the paper
    'heart_attack 98 x3 x4'
    ## s62 in the paper
    'heart_attack 63 x4 x13'
    ## education and capital gain, class 0 (at most 50K yearly); the variants differ in other features than
    ## the continuous ones (age, education, hours per week)
    'adult 98 x3 x9'
    ## occupation and hours per week, class 1 (more than 50K yearly)
    'adult 88 x5 x11'
)

failed=0

for kind in ${KINDS[@]}; do
    pick_k=0
    for pick in "${PICKS[@]}"; do
        pick_char=$(printf "\\$(printf '%03o' $((97+$pick_k)))\n")
        (( ++pick_k ))

        read -r model_base orig_s var1 var2 <<<"$pick"

        dataset=$(mode_dataset $model_base)
        dataset_base=$(basename "$dataset" .csv)
        dataset_base=${dataset_base#${model_base}_}
        s=$(mode_sample $model_base $orig_s) || {
            printf 'Skipping %s sample %s: not in %s\n' $model_base $orig_s "$dataset"
            continue
        }
        model="$DATA_DIR/models/$model_base/${model_base}_${width}x$l.nnet"
        ## The features in the real units on the axes
        domains="$DATA_DIR/domains/$model_base/${model_base}.csv"

        ## '<variant> <experiment> <color> <line style> <marker> <label>' (marker - for none): ours (with more
        ## experiments, each of them), then the tools at every epsilon (in the legend, not 100%: it restricts
        ## nothing)
        entries=()
        for variant in ${KIND_VARIANTS[$kind]}; do
            if [[ -n ${EXPERIMENTS[$kind]} ]]; then
                for experiment in ${EXPERIMENTS[$kind]}; do
                    entries+=("$variant $experiment ${COLORS[$variant,$experiment]} ${LINE_STYLES[$variant,$experiment]} ${MARKERS[$variant,$experiment]} ${LABELS[$variant,$experiment]}")
                done
                continue
            fi
            label=${KIND_VARIANT_LABELS[$kind,$variant]:-${LABELS[$variant]}}
            entries+=("$variant $strategy ${COLORS[$variant]} solid - $label")
        done
        for variant in ${KIND_TOOLS[$kind]}; do
            for percent in ${EPSILON_PERCENTS[@]}; do
                entries+=("$variant eps$percent ${COLORS[$variant,$percent]} ${LINE_STYLES[$percent]} - ${TOOL_LABELS[$variant]}$( (( $percent == 100 )) || printf ' (ε=%s%%)' $percent )")
            done
        done

        fexps=()
        labels=()
        colors=()
        line_styles=()
        markers=()
        for entry in "${entries[@]}"; do
            read -r variant experiment color line_style marker label <<<"$entry"
            fexp="$EXPLANATION_DIR/$model_base/${width}x$l/$dataset_base/$variant/$experiment.phi.txt"
            [[ -r $fexp ]] || {
                printf 'Skipping %s ...\n' "$fexp"
                continue
            }
            fexps+=("$fexp")
            labels+=("$label")
            colors+=($color)
            line_styles+=($line_style)
            markers+=("${marker#-}")
        done
        (( ${#fexps[@]} )) || continue

        fimg="$OUTPUT_DIR/fig-6_${kind}_${model_base}_${width}x${l}_${pick_char}-sample-${orig_s}_${strategy%%_*}_vars-${var1}-${var2}.png"
        printf 'Generating %s ...\n' "$fimg"
        "$PYTHON" "$SPEXPLAIN" interpret "${fexps[@]}" "slice vars $var1 $var2" "$dataset" --model "$model" --visualize fspace --visualization-domains "$domains" --labels "$(IFS=,; printf %s "${labels[*]}")" --colors "$(IFS=,; printf %s "${colors[*]}")" --line-styles "$(IFS=,; printf %s "${line_styles[*]}")" --markers "$(IFS=,; printf %s "${markers[*]}")" --samples $s --output-visualization "$fimg" -q || (( ++failed ))
    done
done

(( $failed )) && {
    printf 'Failed: %d\n' $failed >&2
    exit 1
}
exit 0
