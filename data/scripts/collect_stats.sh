#!/usr/bin/env bash

SCRIPTS_DIR=$(dirname "$0")

STATS_SCRIPT="$SCRIPTS_DIR/stats.awk"

source "$SCRIPTS_DIR/lib/analyze"

function usage {
    printf "USAGE: %s <explanations_dir>... <experiments_spec> [[+]consecutive] [<max_samples>] [<filter_regex>] [<OPTIONS>]\n" "$0"
    printf "OPTIONS:\n"
    printf "\t--exclude-column <name>\t\tExclude given column\n"
    printf "\t--average-variant [<regex>]\t\tAverage columns for all rows of each variant [matching the regex] (can be repeated)\n"
    printf "ENV. VARIABLES:\n"
    printf "\tALLOW_PARTIAL=1\t\tAccept experiments that processed only the first samples of the dataset\n"
    printf "\tCHECK_TERMS=1\t\tAlso count the terms of the explanations (slow on large files) and check them against the stats\n"

    [[ -n $1 ]] && exit $1
}

read_explanation_dirs "$@" || usage $? >&2
shift ${#VARIANTS[@]}

read_experiments_spec "$1" || usage $? >&2
shift

maybe_read_consecutive "$1" && shift
maybe_read_max_samples "$1" && shift

[[ -n $1 && ! $1 =~ ^-- ]] && {
    FILTER="$1"
    shift
}

AVERAGE_FILTERS=()

declare -A {SUM_STR,COUNT}_perc_features
declare -A {SUM_STR,COUNT}_perc_fixed_features
declare -A {SUM_STR,COUNT}_perc_dimension
declare -A {SUM_STR,COUNT}_nterms
declare -A {SUM_STR,COUNT}_size_mb
declare -A {SUM_STR,COUNT}_nchecks
declare -A {SUM_STR,COUNT}_perc_completed
declare -A {SUM_STR,COUNT}_avg_time_s
declare -A {SUM_STR,COUNT}_avg_par2

FORMAT_perc_features='%.1f%%'
FORMAT_perc_fixed_features='%.1f%%'
FORMAT_perc_dimension='%.1f%%'
FORMAT_nterms='%.1f'
FORMAT_size_mb='%.2f'
FORMAT_nchecks='%.1f'
FORMAT_perc_completed='%.1f%%'
FORMAT_avg_time_s='%.2f'
FORMAT_avg_par2=$FORMAT_avg_time_s

declare -A EXCLUDE_COLUMNS

while [[ -n $1 ]]; do
    opt="$1"
    shift
    case "$opt" in
        --exclude-column)
            [[ -z $1 ]] && {
                printf "Option '%s': expected column name.\n" "$opt" >&2
                usage 2 >&2
            }
            EXCLUDE_COLUMNS["$1"]=1
            shift
            ;;

        --average-variant)
            if [[ -n $1 ]]; then
                AVERAGE_FILTERS+=("$1")
            else
                AVERAGE_FILTERS+=('.*')
            fi
            shift
            ;;
    esac
done

set_experiment_names

EXPERIMENT_MAX_WIDTH=$(( 1 + $MAX_EXPERIMENT_FULL_NAMES_LEN ))

FEATURES_CAPTION='%features'
FEATURES_MAX_WIDTH=${#FEATURES_CAPTION}

FIXED_CAPTION='%fixed'
FIXED_MAX_WIDTH=${#FIXED_CAPTION}

DIMENSION_CAPTION='%dimension'
DIMENSION_MAX_WIDTH=${#DIMENSION_CAPTION}

TERMS_CAPTION='#terms'
TERMS_MAX_WIDTH=${#TERMS_CAPTION}

SIZE_MB_CAPTION='size [MB]'
SIZE_MB_MAX_WIDTH=${#SIZE_MB_CAPTION}

CHECKS_CAPTION='#checks'
CHECKS_MAX_WIDTH=${#CHECKS_CAPTION}

COMPLETED_CAPTION='%completed'
COMPLETED_MAX_WIDTH=${#COMPLETED_CAPTION}

AVG_TIME_CAPTION='time [s]'
AVG_TIME_MAX_WIDTH=${#AVG_TIME_CAPTION}

AVG_PAR2_CAPTION='PAR-2'
AVG_PAR2_MAX_WIDTH=${#AVG_PAR2_CAPTION}

## The mean number of the terms (Boolean atoms) of the explanations, as the engine counts them
## (OpenSMTVerifier::termSizeOf): and/or sum their arguments, not its argument, any other term counts 1
## (e.g. a relation with any arithmetic inside, ite included); the lines of the failed samples (<null>, ...) count 0
function compute_term_size {
    local phi_file="$1"
    local n_lines=$2

    awk -v n_lines=$n_lines -v format="$FORMAT_nterms" '
        function connective(op) { return op == "and" || op == "or" || op == "not" }
        !/^\(/ { next }
        {
            gsub(/\(/, " ( ")
            gsub(/\)/, " ) ")
            n = split($0, tokens, " ")
            depth = 0
            for (i = 1; i <= n; i++) {
                token = tokens[i]
                if (token == "(") {
                    head[++depth] = ""
                    sum[depth] = 0
                } else if (token == ")") {
                    size = connective(head[depth]) ? sum[depth] : 1
                    if (--depth == 0) total += size
                    else if (connective(head[depth])) sum[depth] += size
                } else if (head[depth] == "") {
                    head[depth] = token
                } else if (connective(head[depth])) {
                    ## A Boolean constant or variable
                    sum[depth]++
                }
            }
        }
        END { printf format, total / n_lines }
    ' "$phi_file"
}

function compute_mb_size {
    local phi_file="$1"
    local n_lines=$2

    du -ck "$phi_file" | tail -n 1 | sed 's/^\([0-9]*\)[^0-9].*$/\1/' | { tr -d '\n'; printf "/($n_lines*1000)\n"; } | bc -l | xargs -I{} printf $FORMAT_size_mb {}
}

PRINTED_HEADER=0

function print_header {
    local dataset_size=$1
    local n_features=$2
    local timeout_per=$3
    local n_correct=$4
    local partial_of=$5

    (( $PRINTED_HEADER )) || {
        HEADER_DATASET_SIZE=$dataset_size
        if [[ -n $partial_of ]]; then
            printf 'Dataset size: %d (partial: first %d of %d samples)\n' $dataset_size $dataset_size $partial_of
        else
            printf 'Dataset size: %d\n' $dataset_size
        fi
        printf 'Number of features: %d\n' $n_features
        [[ -n $timeout_per ]] && printf 'Timeout per sample [s]: %s\n' $timeout_per
        printf 'Classification accuracy: %s%%\n' $n_correct
        printf '\n'

        printf "%${EXPERIMENT_MAX_WIDTH}s" experiments
        [[ -z ${EXCLUDE_COLUMNS[$FEATURES_CAPTION]} ]] && printf " | %s" "$FEATURES_CAPTION"
        [[ -z ${EXCLUDE_COLUMNS[$FIXED_CAPTION]} ]] && printf " | %s" "$FIXED_CAPTION"
        [[ -z ${EXCLUDE_COLUMNS[$DIMENSION_CAPTION]} ]] && printf " | %s" "$DIMENSION_CAPTION"
        [[ -z ${EXCLUDE_COLUMNS[$TERMS_CAPTION]} ]] && printf " | %s" "$TERMS_CAPTION"
        [[ -z ${EXCLUDE_COLUMNS[$SIZE_MB_CAPTION]} ]] && printf " | %s" "$SIZE_MB_CAPTION"
        [[ -z ${EXCLUDE_COLUMNS[$CHECKS_CAPTION]} ]] && printf " | %s" "$CHECKS_CAPTION"
        printf " | %s" "$COMPLETED_CAPTION"
        printf " | %s" "$AVG_TIME_CAPTION"
        [[ -z ${EXCLUDE_COLUMNS[$AVG_PAR2_CAPTION]} ]] && printf " | %s" "$AVG_PAR2_CAPTION"
        printf "\n"

        PRINTED_HEADER=1
    }
}

ERR_FILE=$(mktemp)

function cleanup {
    rm $ERR_FILE

    exit $1
}

function store_var_into_str_array {
    local var_id=$1

    local -n lvar=$var_id

    local -n lformat=FORMAT_${var_id}
    local -n lstr_array=${var_id}_str_array

    local str
    if [[ $lvar == X ]]; then
        str="$lvar"
    else
        str=$(printf "${lformat}" "$lvar")
    fi

    lstr_array+=("$str")
}

function postprocess_str_var {
    local str_var_id=$1
    local experiment_full="$2"

    local -n lstr=$str_var_id
    [[ $lstr =~ ^@ ]] || return 0
    case $lstr in
        @SKIP)
            return 1
            ;;
        @AVG)
            local var_id=${str_var_id%_str}
            local -n lsum_str_array=SUM_STR_${var_id}
            local -n lcnt_array=COUNT_${var_id}

            local filter="$experiment_full"
            local sum_str=${lsum_str_array["$filter"]}
            local cnt=${lcnt_array["$filter"]}

            local -n lformat=FORMAT_${var_id}
            if [[ $sum_str =~ X ]]; then
                lstr=X
            else
                local avg=$(bc -l <<<"(${sum_str}0)/$cnt")
                lstr=$(printf "${lformat}" $avg)
            fi

            return 0
            ;;
    esac
}

for vidx in ${!VARIANTS[@]}; do
    variant="${VARIANTS[$vidx]}"
    explanations_dir="${EXPLANATIONS_DIRS[$vidx]}"

    experiment_array=()
    perc_features_str_array=()
    perc_fixed_features_str_array=()
    perc_dimension_str_array=()
    nterms_str_array=()
    size_mb_str_array=()
    nchecks_str_array=()
    perc_completed_str_array=()
    avg_time_s_str_array=()
    avg_par2_str_array=()

    for experiment in ${lEXPERIMENT_NAMES[@]}; do
        experiment_stem=$experiment
        experiment_full="${variant}/${experiment}"

        [[ -n $FILTER && ! $experiment_full =~ $FILTER ]] && continue

        [[ -n $MAX_SAMPLES ]] && experiment_stem=$MAX_SAMPLES_NAME/$experiment_stem

        stats_file="${explanations_dir}/${experiment_stem}.stats.txt"
        [[ -r $stats_file ]] || {
            printf "File '%s' is not a readable.\n" "$stats_file" >&2
            cleanup 1
        }

        time_file="${explanations_dir}/${experiment_stem}.time.txt"
        [[ -r $time_file ]] || {
            printf "File '%s' is not a readable.\n" "$time_file" >&2
            cleanup 1
        }

        times_file="${explanations_dir}/${experiment_stem}.times.txt"
        [[ -r $times_file ]] || {
            printf "File '%s' is not a readable.\n" "$times_file" >&2
            cleanup 1
        }

        phi_file="${explanations_dir}/${experiment_stem}.phi.txt"
        [[ -r $phi_file ]] || {
            printf "File '%s' is not a readable.\n" "$phi_file" >&2
            cleanup 1
        }

        stats=$(awk -v allow_partial="${ALLOW_PARTIAL:-0}" -f "$STATS_SCRIPT" "$stats_file" 2>$ERR_FILE)
        size=$(sed -n 's/^Total:[^0-9]*\([0-9]*\)$/\1/p' <<<"$stats")
        partial_of=$(sed -n 's/^Partial of:[^0-9]*\([0-9]*\)$/\1/p' <<<"$stats")
        features=$(sed -n 's/^Features:[^0-9]*\([0-9]*\)$/\1/p' <<<"$stats")
        timeout_per=$(sed -n 's/^Timeout per[^0-9]*\([0-9].*\)$/\1/p' <<<"$stats")
        n_correct=$(sed -n 's/^[^#]*#correct classifications[^0-9]*\([0-9][^%]*\)%$/\1/p' <<<"$stats")

        print_header "$size" "$features" "$timeout_per" "$n_correct" "$partial_of"
        [[ -n $size && $size != $HEADER_DATASET_SIZE ]] && {
            printf "WARNING: %s processed %s samples, but the header says %s; its row is not directly comparable.\n" "$experiment_full" "$size" "$HEADER_DATASET_SIZE" >&2
        }

        time_str=$(sed -n 's/^user[^0-9]*\([0-9].*\)$/\1/p' <"$time_file")
        if [[ -z $time_str ]]; then
            n_timeouts_stats=X
            # perc_timeouts=X
            perc_completed=X
            perc_features=X
            perc_fixed_features=X
            perc_dimension=X
            nterms=X
            size_mb=X
            nchecks=X
            avg_time_s=X
            avg_par2=X
        else
            [[ -s $ERR_FILE ]] && {
                cat $ERR_FILE >&2
                cleanup 3
            }

            n_timeouts_stats=$(sed -n 's/^Timeouts:[^0-9]*\([0-9]*\)$/\1/p' <<<"$stats")
            # perc_timeouts=$(sed -n 's/^.*#timeouts: \([^%]*\)%.*$/\1/p' <<<"$stats")
            perc_completed=$(sed -n 's/^.*#completed: \([^%]*\)%.*$/\1/p' <<<"$stats")
            nchecks=$(sed -n 's/^.*#checks: \(.*\)$/\1/p' <<<"$stats")

            ## '<null>' in the times of older engines; the skipped samples ('<skipped>') are not counted
            n_timeouts=$(grep -c -e '<timeout>' -e '<null>' <"$times_file")
            [[ $n_timeouts == $n_timeouts_stats ]] || {
                printf "%s: encountered inconsistency: stats.n_timeouts != n_timeouts(times): %s != %s\n" $experiment_stem "$n_timeouts_stats" "$n_timeouts" >&2
                cleanup 3
            }

            ## The input explanations (-E) that are not explanations
            n_invalid=$(grep -c -e '<invalid>' <"$times_file")
            completed=$(( $size - $n_timeouts - $n_invalid ))
            if (( $completed > 0 )); then
                perc_features=$(sed -n 's/^.*#any features: \([^%]*\)%.*$/\1/p' <<<"$stats")
                perc_fixed_features=$(sed -n 's/^.*#fixed features: \([^%]*\)%.*$/\1/p' <<<"$stats")
                nterms_stats=$(sed -n 's/^.*#terms: \(.*\)$/\1/p' <<<"$stats")

                if [[ -z $perc_fixed_features ]]; then
                    perc_fixed_features=X
                    perc_dimension=X
                else
                    perc_dimension=$(bc -l <<<"100 - $perc_fixed_features")
                fi

                ## Counting the terms of the explanations takes most of the time on large files
                if [[ $CHECK_TERMS == 1 ]]; then
                    nterms=$(compute_term_size "$phi_file" $completed)
                    ## Missing in the stats of older engines (abductive explanations)
                    [[ -z $nterms_stats ]] && nterms_stats=$nterms
                    (( $(bc -l <<<"diff = $nterms - $nterms_stats; thres = 0.2; diff >= -thres && diff <= thres") )) || {
                        printf "%s: encountered inconsistency: stats.termSize !~ termSize(phi): %s != %s\n" $experiment_stem "$nterms_stats" "$nterms" >&2
                        cleanup 3
                    }
                else
                    nterms=${nterms_stats:-X}
                fi

                size_mb=$(compute_mb_size "$phi_file" $completed)

                time_min=${time_str%%m*}
                time_s=${time_str##*m}
                time_s=${time_s%s}
                total_time_s=$(bc -l <<<"${time_min}*60 + ${time_s}")
                ## this would include timeouts
                # avg_time_s=$(bc -l <<<"${total_time_s}/${size}")
                avg_time_s=$(awk 'BEGIN{ sum=0; cnt=0; } /^[0-9.]/{ sum+=$1; cnt++; } END{ printf("'"$FORMAT_avg_time_s"'\n", sum/cnt) }' <"$times_file")
            else
                perc_features=X
                perc_fixed_features=X
                perc_dimension=X
                nterms=X
                size_mb=X
                avg_time_s=X
            fi

            if [[ -n $timeout_per ]]; then
                avg_par2=$(awk 'BEGIN{ sum=0; cnt=0; } /^[0-9.]/{ sum+=$1; cnt++; } /<timeout>|<null>/{ sum+=2*'$timeout_per'; cnt++; } END{ printf("'"$FORMAT_avg_par2"'\n", sum/cnt) }' <"$times_file")
            else
                avg_par2=X
            fi
        fi

        for avg_filter in "${AVERAGE_FILTERS[@]}"; do
            [[ $experiment =~ $avg_filter ]] || continue

            variant_avg_filter="${variant}/${avg_filter}"

            SUM_STR_perc_features["$variant_avg_filter"]+="$perc_features+"
            SUM_STR_perc_fixed_features["$variant_avg_filter"]+="$perc_fixed_features+"
            SUM_STR_perc_dimension["$variant_avg_filter"]+="$perc_dimension+"
            SUM_STR_nterms["$variant_avg_filter"]+="$nterms+"
            SUM_STR_size_mb["$variant_avg_filter"]+="$size_mb+"
            SUM_STR_nchecks["$variant_avg_filter"]+="$nchecks+"
            SUM_STR_perc_completed["$variant_avg_filter"]+="$perc_completed+"
            SUM_STR_avg_time_s["$variant_avg_filter"]+="$avg_time_s+"
            SUM_STR_avg_par2["$variant_avg_filter"]+="$avg_par2+"
            (( COUNT_perc_features["$variant_avg_filter"] ++ ))
            (( COUNT_perc_fixed_features["$variant_avg_filter"] ++ ))
            (( COUNT_perc_dimension["$variant_avg_filter"] ++ ))
            (( COUNT_nterms["$variant_avg_filter"] ++ ))
            (( COUNT_size_mb["$variant_avg_filter"] ++ ))
            (( COUNT_nchecks["$variant_avg_filter"] ++ ))
            (( COUNT_perc_completed["$variant_avg_filter"] ++ ))
            (( COUNT_avg_time_s["$variant_avg_filter"] ++ ))
            (( COUNT_avg_par2["$variant_avg_filter"] ++ ))

            if (( ${COUNT_perc_completed["$variant_avg_filter"]} == 1 )); then
                perc_features_str_array+=(@AVG)
                perc_fixed_features_str_array+=(@AVG)
                perc_dimension_str_array+=(@AVG)
                nterms_str_array+=(@AVG)
                size_mb_str_array+=(@AVG)
                nchecks_str_array+=(@AVG)
                perc_completed_str_array+=(@AVG)
                avg_time_s_str_array+=(@AVG)
                avg_par2_str_array+=(@AVG)
            else
                perc_features_str_array+=(@SKIP)
                perc_fixed_features_str_array+=(@SKIP)
                perc_dimension_str_array+=(@SKIP)
                nterms_str_array+=(@SKIP)
                size_mb_str_array+=(@SKIP)
                nchecks_str_array+=(@SKIP)
                perc_completed_str_array+=(@SKIP)
                avg_time_s_str_array+=(@SKIP)
                avg_par2_str_array+=(@SKIP)
            fi

            experiment_array+=("$variant_avg_filter")

            continue 2
        done

        experiment_array+=("$experiment_full")

        store_var_into_str_array perc_features
        store_var_into_str_array perc_fixed_features
        store_var_into_str_array perc_dimension
        store_var_into_str_array nterms
        store_var_into_str_array size_mb
        store_var_into_str_array nchecks
        store_var_into_str_array perc_completed
        store_var_into_str_array avg_time_s
        store_var_into_str_array avg_par2
    done

    for idx in ${!experiment_array[@]}; do
        experiment_full="${experiment_array[$idx]}"

        perc_features_str="${perc_features_str_array[$idx]}"
        perc_fixed_features_str="${perc_fixed_features_str_array[$idx]}"
        perc_dimension_str="${perc_dimension_str_array[$idx]}"
        nterms_str="${nterms_str_array[$idx]}"
        size_mb_str="${size_mb_str_array[$idx]}"
        nchecks_str="${nchecks_str_array[$idx]}"
        perc_completed_str="${perc_completed_str_array[$idx]}"
        avg_time_s_str="${avg_time_s_str_array[$idx]}"
        avg_par2_str="${avg_par2_str_array[$idx]}"

        postprocess_str_var perc_features_str "$experiment_full" || continue
        postprocess_str_var perc_fixed_features_str "$experiment_full" || continue
        postprocess_str_var perc_dimension_str "$experiment_full" || continue
        postprocess_str_var nterms_str "$experiment_full" || continue
        postprocess_str_var size_mb_str "$experiment_full" || continue
        postprocess_str_var nchecks_str "$experiment_full" || continue
        postprocess_str_var perc_completed_str "$experiment_full" || continue
        postprocess_str_var avg_time_s_str "$experiment_full" || continue
        postprocess_str_var avg_par2_str "$experiment_full" || continue

        printf "%${EXPERIMENT_MAX_WIDTH}s" "$experiment_full"
        [[ -z ${EXCLUDE_COLUMNS[$FEATURES_CAPTION]} ]] && printf " | %${FEATURES_MAX_WIDTH}s" "$perc_features_str"
        [[ -z ${EXCLUDE_COLUMNS[$FIXED_CAPTION]} ]] && printf " | %${FIXED_MAX_WIDTH}s" "$perc_fixed_features_str"
        [[ -z ${EXCLUDE_COLUMNS[$DIMENSION_CAPTION]} ]] && printf " | %${DIMENSION_MAX_WIDTH}s" "$perc_dimension_str"
        [[ -z ${EXCLUDE_COLUMNS[$TERMS_CAPTION]} ]] && printf " | %${TERMS_MAX_WIDTH}s" "$nterms_str"
        [[ -z ${EXCLUDE_COLUMNS[$SIZE_MB_CAPTION]} ]] && printf " | %${SIZE_MB_MAX_WIDTH}s" "$size_mb_str"
        [[ -z ${EXCLUDE_COLUMNS[$CHECKS_CAPTION]} ]] && printf " | %${CHECKS_MAX_WIDTH}s" "$nchecks_str"
        printf " | %${COMPLETED_MAX_WIDTH}s" "$perc_completed_str"
        printf " | %${AVG_TIME_MAX_WIDTH}s" "$avg_time_s_str"
        [[ -z ${EXCLUDE_COLUMNS[$AVG_PAR2_CAPTION]} ]] && printf " | %${AVG_PAR2_MAX_WIDTH}s" "$avg_par2_str"
        printf "\n"
    done
done

cleanup 0
