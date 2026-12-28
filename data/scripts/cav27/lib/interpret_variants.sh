#!/usr/bin/env bash
## Fig. 6: slices of the explanations of heart_attack and loan, from the results of the mode, of two kinds per sample
## and model: fig-6_ours_*: ours only, all the variants (fix-all, guide-all, naive, hybrid); fig-6_sota_*: fix-all
## and the other tools, VeriX-plus and CORA (of runme.sh run-verix-plus and run-cora) at every epsilon
## (EPSILON_PERCENTS in modes.sh)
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

export OUTPUT_DIR="$DATA_DIR/output/cav27/$MODE"

mkdir -p "$OUTPUT_DIR" >/dev/null || exit $?

width=50

## The kinds of the figures: ours (all the variants) and sota (fix-all and the other tools); the variants of ours of
## each kind, and the other tools (their variants, with their names in the legend)
KINDS=(ours sota)
declare -A KIND_VARIANTS=(
    [ours]='fix-all guide-all naive hybrid'
    [sota]='fix-all'
)
declare -A KIND_TOOLS=(
    [ours]=''
    [sota]='verix cora'
)
declare -A TOOL_LABELS=([verix]=VeriX+ [cora]=CORA)
strategy=itp_aweak_bstrong

## '<model_base> <sample> <var1> <var2>', the samples are those of the original s100 dataset (from 1);
## mode_sample gives their index in the mode's dataset
PICKS=(
    ## s97 in the paper
    'heart_attack 98 x3 x4'
    ## s62 in the paper
    'heart_attack 63 x4 x13'
    ## s7 in the paper
    'loan 8 x5 x7'
    ## s69 in the paper
    'loan 70 x1 x5'
)

failed=0

for kind in ${KINDS[@]}; do
    for l in 1 4; do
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
            domains="$DATA_DIR/domains/$model_base/${model_base}.csv"

            ## '<variant> <experiment> <label>': ours, then the tools at every epsilon (in the legend, not 100%: it
            ## restricts nothing)
            entries=()
            for variant in ${KIND_VARIANTS[$kind]}; do
                entries+=("$variant $strategy $variant")
            done
            for variant in ${KIND_TOOLS[$kind]}; do
                for percent in ${EPSILON_PERCENTS[@]}; do
                    entries+=("$variant eps$percent ${TOOL_LABELS[$variant]}$( (( $percent == 100 )) || printf ' (ε=%s%%)' $percent )")
                done
            done

            fexps=()
            labels=()
            for entry in "${entries[@]}"; do
                read -r variant experiment label <<<"$entry"
                fexp="$EXPLANATION_DIR/$model_base/${width}x$l/$dataset_base/$variant/$experiment.phi.txt"
                [[ -r $fexp ]] || {
                    printf 'Skipping %s ...\n' "$fexp"
                    continue
                }
                fexps+=("$fexp")
                labels+=("$label")
            done
            (( ${#fexps[@]} )) || continue

            fimg="$OUTPUT_DIR/fig-6_${kind}_${model_base}_${width}x${l}_${pick_char}-sample-${orig_s}_${strategy%%_*}_vars-${var1}-${var2}.png"
            printf 'Generating %s ...\n' "$fimg"
            "$PYTHON" "$SPEXPLAIN" interpret "${fexps[@]}" "slice vars $var1 $var2" "$dataset" --model "$model" --visualize fspace --labels "$(IFS=,; printf %s "${labels[*]}")" --samples $s --output-visualization "$fimg" -q || (( ++failed ))
        done
    done
done

(( $failed )) && {
    printf 'Failed: %d\n' $failed >&2
    exit 1
}
exit 0
