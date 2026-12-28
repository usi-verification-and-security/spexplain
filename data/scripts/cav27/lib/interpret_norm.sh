#!/usr/bin/env bash
## Fig. 7: the norm of the mnist explanations, from the results of the mode: guide-all, fix-all, and VeriX-plus and
## CORA per epsilon (EPSILON_PERCENTS in modes.sh)
## USAGE: bash lib/interpret_norm.sh [<mode>]   (default: smoke)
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

model_base=mnist
dataset=$(mode_dataset $model_base)
dataset_base=$(basename "$dataset" .csv)
dataset_base=${dataset_base#${model_base}_}
width=50

## The query of the figure
query='norm min, inv'

## The samples of the original s100 dataset; mode_sample gives their index in the mode's dataset
for orig_s in 1 7; do
    s=$(mode_sample $model_base $orig_s) || {
        printf 'Skipping sample %s: not in %s\n' $orig_s "$dataset"
        continue
    }
    for l in 1 4; do
        variant_k=0
        for variant in guide-all fix-all ${EPSILON_PERCENTS[@]/#/verix-eps} ${EPSILON_PERCENTS[@]/#/cora-eps}; do
            variant_char=$(printf "\\$(printf '%03o' $((97+$variant_k)))\n")
            (( ++variant_k ))

            if [[ $variant =~ ^(verix|cora)- ]]; then
                strategy=${variant#*-}
                variant=${variant%%-*}
            else
                strategy=itp_aweak_bstrong
            fi

            fexp="$EXPLANATION_DIR/$model_base/${width}x$l/$dataset_base/$variant/${strategy}.phi.txt"
            [[ -r $fexp ]] || {
                printf 'Skipping %s ...\n' "$fexp"
                continue
            }

            fimg="$OUTPUT_DIR/fig-7_sample-${orig_s}_${variant_char}-${variant}_${strategy%%_*}_layer-${l}.png"
            printf 'Generating %s ...\n' "$fimg"
            "$PYTHON" "$SPEXPLAIN" interpret "$fexp" "$query" "$dataset" --visualize 'pixel center' --samples $s --output-visualization "$fimg" -q &
        done
        ## Not all the interpretations of the samples at once
        wait

        is_smoke_mode && break
    done
done

wait || {
    printf 'Failed: %d\n' $failed >&2
    exit 1
}
exit 0
