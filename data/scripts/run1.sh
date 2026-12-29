#!/usr/bin/env bash

SCRIPTS_DIR=$(dirname "$0")

source "$SCRIPTS_DIR/lib/run"

function usage {
    printf "USAGE: %s <nn_model_fn> <dataset_fn> <exp_strategies_spec> [<name>] [<max_samples>] <args>...\n" "$0"
    printf "\nENVIRONMENT (among others):\n"
    printf "\tDOMAIN_MIN, DOMAIN_MAX\tInput domain bounds, passed as --domain-min/--domain-max: one number for all\n"
    printf "\t\t\t\tfeatures, or one per feature (comma-separated). Default: the bounds of the\n"
    printf "\t\t\t\tNNet file, [0,1] for ONNX\n"
    printf "\tSHUFFLE_SAMPLES\t\tSet to 0 to take the first <max_samples> samples instead of a\n"
    printf "\t\t\t\t(seeded) shuffled subset (default: 1)\n"

    [[ -n $1 ]] && exit $1
}

[[ -z $1 || -z $2 ]] && usage 1 >&2

set_output_dir_from_model_dataset "$1" "$2" || usage $? >&2
shift 2

[[ -z $1 || $1 == short ]] && usage 1 >&2
STRATEGIES="$1"
shift

if [[ -z $1 || $1 == short || $1 =~ ^- ]]; then
    set_experiment_name_from_strategies EXPERIMENT "$STRATEGIES"
else
    EXPERIMENT="$1"
    shift
fi

maybe_read_max_samples "$1" && shift

[[ $1 == short ]] && usage 1 >&2

set_cmd
set_timeout

[[ -n $VARIANT ]] && {
    maybe_find_options_for_variant "$VARIANT" VAR_OPTIONS
}

activations="${MODEL/models\//neuron_activations\/}"
activations="${activations%.*}.txt"
## The activations are indexed by the samples of the dataset, so each dataset has its own in <dataset>/,
## named as the results directory, e.g. s100_scaled or s100_scaled_short; or else those directly next to <dataset>/,
## for the benchmarks not moved yet (loan; to be removed then)
## OUTPUT_DIR is <...>/<dataset>/<variant>
dataset_dir=$(basename "$(dirname "$OUTPUT_DIR")")
dataset_activations="$(dirname "$activations")/$dataset_dir/$(basename "$activations")"
[[ -r $dataset_activations ]] && activations="$dataset_activations"
for options_var in VAR_OPTIONS OPTIONS; do
    declare -n lOPTIONS=$options_var
    for opt in --input-{fix,guide}-sample-neuron-activations; do
        [[ $lOPTIONS =~ ${opt}=\"\" ]] || continue
        ## Otherwise the engine would get an empty file name
        [[ -r $activations ]] || {
            printf "Neuron activations not found: %s\n" "$activations" >&2
            exit 1
        }
        lOPTIONS="${lOPTIONS//${opt}=\"\"/${opt}=\"$activations\"}"
    done
done

declare -a options
options=(
    --quiet
    --format=smtlib2
)

[[ -n $DOMAIN_MIN ]] && options+=(--domain-min=$DOMAIN_MIN)
[[ -n $DOMAIN_MAX ]] && options+=(--domain-max=$DOMAIN_MAX)

[[ -n $MAX_SAMPLES ]] && {
    OUTPUT_DIR+=/$MAX_SAMPLES_NAME
    (( ${SHUFFLE_SAMPLES:-1} )) && options+=(--shuffle-samples)
    options+=(--max-samples=$MAX_SAMPLES)
}

[[ -n $TIMEOUT_PER ]] && {
    [[ $TIMEOUT_PER =~ ^[0-9]+(\.[0-9]*)?[smhd]?$ ]] || {
        printf "Unrecognized timeout per explanations: %s\n" "$TIMEOUT_PER" >&2
        usage 1 >&2
    }
    if [[ $TIMEOUT_PER =~ d$ ]]; then
        TIMEOUT_PER_MS=$(bc -l <<<"${TIMEOUT_PER%d} * 1000 * 60 * 60 * 24")
    elif [[ $TIMEOUT_PER =~ h$ ]]; then
        TIMEOUT_PER_MS=$(bc -l <<<"${TIMEOUT_PER%h} * 1000 * 60 * 60")
    elif [[ $TIMEOUT_PER =~ m$ ]]; then
        TIMEOUT_PER_MS=$(bc -l <<<"${TIMEOUT_PER%m} * 1000 * 60")
    else
        TIMEOUT_PER_MS=$(bc -l <<<"${TIMEOUT_PER%s} * 1000")
    fi
    TIMEOUT_PER_MS=${TIMEOUT_PER_MS%.*}

    options+=(--time-limit-per=$TIMEOUT_PER_MS)
}

mkdir -p "$OUTPUT_DIR" >/dev/null || exit $?

function set_file {
    local file_var=$1
    local experiment="$2"
    local type=$3

    local -n lfile=$file_var
    lfile="${OUTPUT_DIR}/${experiment}.${type}.txt"
}

for t in out err phi stats times time; do
    set_file ${t}_file "$EXPERIMENT" $t
done

[[ -n $SRC_EXPERIMENT ]] && {
    set_file src_phi_file "$SRC_EXPERIMENT" phi

    options+=(--input-explanations=\"$src_phi_file\")
}

options+=(
    --output-explanations=\"$phi_file\"
    --output-stats=\"$stats_file\"
    --output-times=\"$times_file\"
)

## The files of a previous run of the job are removed rather than rewritten: the new ones get new inodes (rewriting a
## file in place may leave the tail of its older, longer version on NFS, e.g. on CSCS), and none of the old results
## stay while the job runs
rm -f -- "$out_file" "$err_file" "$phi_file" "$stats_file" "$times_file" "$time_file"

## The time file gets the peak memory of the job (maxrss <KB>, by GNU time if any) and its times (real, user, sys);
## it is truncated first and then appended to, so that the two do not overwrite each other
peak_mem_cmd=
[[ -x /usr/bin/time ]] && peak_mem_cmd="/usr/bin/time -a -o \"$time_file\" -f 'maxrss %M KB'"

exec $TIMEOUT_CMD bash -c ": >\"$time_file\"; { time $peak_mem_cmd ${CMD} \"$MODEL\" \"$DATASET\" \"$STRATEGIES\" ${options[*]} $VAR_OPTIONS $OPTIONS "'"$@"'" >\"$out_file\" 2>\"$err_file\" ; } 2>>\"$time_file\"" spexplain "$@"
