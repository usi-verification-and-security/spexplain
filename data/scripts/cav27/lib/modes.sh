## Settings of the runme.sh modes: which benchmarks, models, variants and experiments each mode
## runs, on which dataset and with which timeouts. Sourced by runme.sh, which sets MODE,
## DATA_DIR, ALL_VARIANTS and ALL_EXPERIMENTS.

MODES=(smoke short long full)

## Returns 0 for the smoke mode
function is_smoke_mode {
    [[ $MODE == smoke ]]
}

NAMES=(heart_attack obesity adult mnist cifar gtsrb)

## The models <name>_<width>x<depth>.nnet: the widths, i.e. the neurons per hidden layer,
## and the depths, i.e. the hidden layers, the same for both widths
WIDTHS=(50 200)
TABULAR_DEPTHS=(1 2 3 4 6 8)
IMAGE_DEPTHS=(1 2 4 8 12 18 24 30)

## <name> -> the depths of its models
function model_depths {
    local name=$1

    case $name in
    heart_attack|obesity|adult) printf "%s" "${TABULAR_DEPTHS[*]}" ;;
    mnist|cifar|gtsrb)         printf "%s" "${IMAGE_DEPTHS[*]}" ;;
    esac
}

## Timeouts per explanation, in the order of NAMES
TIMEOUT_PERS=(      5m   5m   5m   10m  10m  14m)
SMOKE_TIMEOUT_PERS=(1m   1m   1m   5m   5m   5m)
SHORT_TIMEOUT_PERS=(200s 200s 200s 300s 400s 600s)

## <name> -> the dataset of the mode
## smoke, short and long use the smaller datasets made by make_mode_datasets.py
## (long contains the samples of short first, then more), full uses the original one
function mode_dataset {
    local name=$1

    if [[ $MODE == full ]]; then
        printf "%s" "$DATA_DIR/datasets/$name/${name}_s100_scaled.csv"
    else
        printf "%s" "$DATA_DIR/datasets/$name/${name}_s100_scaled_$MODE.csv"
    fi
}

## <index in NAMES> -> the timeout per explanation of the mode
function mode_timeout_per {
    local i=$1

    case $MODE in
    smoke) printf "%s" ${SMOKE_TIMEOUT_PERS[$i]} ;;
    short) printf "%s" ${SHORT_TIMEOUT_PERS[$i]} ;;
    *)     printf "%s" ${TIMEOUT_PERS[$i]} ;;
    esac
}

## The largest depth of the FC models whose explanations relaxed-features analyzes (of runme.sh,
## RELAXED_MAX_DEPTH overrides it); smoke runs only the models up to 50x4 anyway
function mode_relaxed_max_depth {
    case $MODE in
    full)        printf "%s" 8 ;;
    long)        printf "%s" 6 ;;
    short|smoke) printf "%s" 4 ;;
    esac
}

## As mode_relaxed_max_depth, of the CNN models (RELAXED_MAX_CNN_DEPTH overrides it)
function mode_relaxed_max_cnn_depth {
    if is_smoke_mode; then
        printf "%s" 1
    else
        printf "%s" 2
    fi
}

## Returns 1 if the mode skips the benchmark
function mode_includes_benchmark {
    local name=$1

    ## The smoke test skips the two slowest benchmarks
    is_smoke_mode && [[ $name =~ ^(cifar|gtsrb)$ ]] && return 1

    return 0
}

## The perturbations epsilon [%] of VeriX-plus and CORA (in the runs and in all the figures and tables, next to ours, which are
## never restricted to a box around the sample)
EPSILON_PERCENTS=(100 25 5)

## <percent> -> the fraction, e.g. 25 -> 0.25
function percent_to_fraction {
    awk -v p=$1 'BEGIN { print p/100 }'
}

## Sets MODE_VARIANTS and MODE_EXPERIMENTS of the mode for the width
## Returns 1 if the mode skips the width
function set_mode_for_width {
    local width=$1

    MODE_VARIANTS=("${ALL_VARIANTS[@]}")
    MODE_EXPERIMENTS=("${ALL_EXPERIMENTS[@]}")

    case $MODE in
    smoke)
        (( $width == 50 )) || return 1
        MODE_VARIANTS=(guide-all fix-all hybrid)
        MODE_EXPERIMENTS=(itp_aweak_bstrong)
        ;;
    short|long)
        (( $width == 50 )) || MODE_EXPERIMENTS=(itp_aweak_bstrong)
        ;;
    esac

    _check_includes ALL_VARIANTS MODE_VARIANTS
    _check_includes ALL_EXPERIMENTS MODE_EXPERIMENTS

    return 0
}

## Jobs left out of the modes; returns 0 if the job is excluded
function is_excluded {
    local name=$1
    local width=$2
    local depth=$3
    local variant=$4

    ## In smoke: only the models up to 50x4
    is_smoke_mode && (( $depth > 4 )) && return 0

    ## In smoke, short and long: the models deeper than the first one where the variant completes no sample
    ## (in long, 2026-12-31), or the next depth if it still completes some
    [[ $MODE == full ]] && return 1

    case $variant in
    naive)
        case $name in
        ## adult: as loan, whose models it replaced (not measured yet)
        heart_attack|adult)
            (( $width == 50 && $depth >= 8 || $width == 200 && $depth >= 3 )) && return 0
            ;;
        obesity)
            (( $width == 50 && $depth >= 6 || $width == 200 && $depth >= 3 )) && return 0
            ;;
        mnist)
            (( $width == 50 && $depth >= 12 || $width == 200 && $depth >= 3 )) && return 0
            ;;
        cifar|gtsrb)
            (( $width == 50 && $depth >= 8 || $width == 200 && $depth >= 3 )) && return 0
            ;;
        esac
        ;;
    guide-all)
        case $name in
        mnist)
            (( $width == 200 && $depth >= 18 )) && return 0
            ;;
        cifar|gtsrb)
            (( $width == 50 && $depth >= 30 || $width == 200 && $depth >= 8 )) && return 0
            ;;
        esac
        ;;
    hybrid)
        case $name in
        cifar|gtsrb)
            (( $width == 200 && $depth >= 24 )) && return 0
            ;;
        esac
        ;;
    esac

    return 1
}

## collect-stats: only these jobs (regex over the job ids <name>/<width>x<depth>/<variant>/<experiment>):
## naive, guide-all, fix-all and hybrid, the itp experiments only (no unsat cores)
STATS_FILTER=${STATS_FILTER:-'^[^/]+/[^/]+/(naive|guide-all|fix-all|hybrid)/itp_'}

## The CNN (ONNX) models data/models/<name>/<CNN_MODEL_SET>/<family><depth>.onnx, run on the same
## datasets and with the same timeouts as the .nnet models of the benchmark (mode_dataset, mode_timeout_per)
CNN_NAMES=(mnist cifar gtsrb)
CNN_MODEL_SET=cnn
## S and AB only in long and full (is_cnn_excluded)
CNN_FAMILIES=(NS NAB S AB)
CNN_DEPTHS=(1 2 3 4 5 6)
## The variants are of ../spec/variants/all, the experiments of EXPERIMENTS_SPEC
CNN_VARIANTS=(naive guide-all fix-all hybrid)
CNN_EXPERIMENTS=(itp_aweak_bstrong)
## All CNN-bench models take pixels in [0,1]; exported for the jobs of GNU parallel
export CNN_DOMAIN_MIN=0
export CNN_DOMAIN_MAX=1

## Sets MODE_CNN_VARIANTS and MODE_CNN_EXPERIMENTS of the mode
function set_cnn_mode {
    MODE_CNN_VARIANTS=("${CNN_VARIANTS[@]}")
    MODE_CNN_EXPERIMENTS=("${CNN_EXPERIMENTS[@]}")

    is_smoke_mode && MODE_CNN_VARIANTS=(guide-all fix-all hybrid)

    _check_includes CNN_VARIANTS MODE_CNN_VARIANTS
    _check_includes ALL_EXPERIMENTS MODE_CNN_EXPERIMENTS
}

## CNN jobs left out of the modes; returns 0 if the job is excluded
function is_cnn_excluded {
    local name=$1
    local family=$2
    local depth=$3
    local variant=$4

    ## In smoke: only the models NS1 and NAB1
    is_smoke_mode && (( $depth > 1 )) && return 0

    ## S and AB only in long and full
    [[ $family == S || $family == AB ]] && [[ $MODE != long && $MODE != full ]] && return 0

    ## VeriX-plus, in all modes: the models deeper than 2, where it completes no sample; the bounds of its traversal
    ## order alone exceed the timeout or the memory limit (MEMOUT_PER) on every model of depth 2 and deeper (single
    ## samples, 2026-12-31)
    [[ $variant == verix ]] && (( $depth > 2 )) && return 0

    ## In smoke, short and long: the models deeper than the first one of the family where the variant completes no
    ## sample (in long, 2026-12-31), as in is_excluded
    [[ $MODE == full ]] && return 1

    case $variant in
    naive)
        case $name/$family in
        mnist/AB|cifar/AB)
            (( $depth > 1 )) && return 0
            ;;
        *)
            (( $depth > 2 )) && return 0
            ;;
        esac
        ;;
    guide-all)
        case $name/$family in
        mnist/NAB)
            (( $depth > 4 )) && return 0
            ;;
        mnist/NS)
            (( $depth > 5 )) && return 0
            ;;
        *)
            (( $depth > 1 )) && return 0
            ;;
        esac
        ;;
    hybrid)
        case $name/$family in
        cifar/AB)
            (( $depth > 4 )) && return 0
            ;;
        cifar/NAB|cifar/S|gtsrb/AB)
            (( $depth > 5 )) && return 0
            ;;
        esac
        ;;
    esac

    return 1
}

## CNN jobs that relaxed-features leaves out besides is_cnn_excluded; returns 0 if the job is excluded:
## Hybrid of cifar and gtsrb from the depth 2, of hours per explanation (more than 6 h for 8 of NS2 in short,
## 2026-12-30), while all the other ones take minutes
function is_relaxed_cnn_excluded {
    local name=$1
    local family=$2
    local depth=$3
    local variant=$4

    [[ $variant == hybrid && $name =~ ^(cifar|gtsrb)$ ]] && (( $depth >= 2 ))
}

## Unsat cores of interpolants, in all modes but smoke, besides the experiments of the mode:
## 'itp aweak, bstrong; ucore min' (the interpolant is computed in the same run, then reduced)
## of heart_attack 50x1, naive and fix-all. They run with OpenSMT (-V opensmt).
UCORE_EXPERIMENTS=(ucore_min_itp_aweak_bstrong)
## The experiments collection that contains them, for collect_stats.sh
export UCORE_EXPERIMENTS_SPEC=ucore_itp

## <name> <width> <depth> <variant> -> the ucore experiments of the job's model and variant
function ucore_experiments {
    local name=$1
    local width=$2
    local depth=$3
    local variant=$4

    [[ $MODE == smoke ]] && return 0

    [[ $name == heart_attack && $variant =~ ^(naive|fix-all)$ ]] && (( $width == 50 && $depth == 1 )) && {
        printf "%s" "${UCORE_EXPERIMENTS[*]}"
    }
    return 0
}

## The interpolation algorithms not in Fig. 6 (fig-6_itp_* of lib/interpret_variants.sh): weaker is mostly not
## convex (a disjunction), which cannot be shown
FIG6_EXCLUDED_EXPERIMENTS=(itp_aweaker_bstrong)

## In smoke, besides the experiments of the mode: the other interpolation algorithms (ALL_EXPERIMENTS) of fix-all
## of heart_attack and adult 50x1, for Fig. 6, but FIG6_EXCLUDED_EXPERIMENTS
## <name> <width> <depth> <variant> -> the job's other experiments
function smoke_itp_experiments {
    local name=$1
    local width=$2
    local depth=$3
    local variant=$4

    is_smoke_mode || return 0

    [[ $name =~ ^(heart_attack|adult)$ && $variant == fix-all ]] && (( $width == 50 && $depth == 1 )) || return 0
    local experiment
    for experiment in ${ALL_EXPERIMENTS[@]}; do
        [[ " ${MODE_EXPERIMENTS[*]} ${FIG6_EXCLUDED_EXPERIMENTS[*]} " == *" $experiment "* ]] || printf "%s " $experiment
    done
    return 0
}

## Returns 0 if the experiment is one of UCORE_EXPERIMENTS
function is_ucore_experiment {
    [[ " ${UCORE_EXPERIMENTS[*]} " == *" $1 "* ]]
}

## The timeout per explanation of the ucore experiments, in all modes (as in the ucore table)
function mode_ucore_timeout_per {
    printf "%s" 20m
}

## The other tools (the state of the art: VeriX-plus of runme.sh run-verix-plus, CORA of run-cora) run on the same
## models, datasets and timeouts as the engine, as the variant of the tool (verix, cora; as in is_excluded),
## for the benchmarks that they support (see verix/verix1.py and cora/cora1.sh): all
SOTA_NAMES=("${NAMES[@]}")
## The tools that also run on the CNN models (CNN_* above, is_cnn_excluded with the tool as the variant): all
SOTA_CNN_TOOLS=(verix cora)
## The memory limit of each explanation of the tools (see lib/memout.sh; of a job of CORA, which explains all its
## samples in one process), above the peak of any job of ours (31 GB, hybrid on gtsrb 200x30); empty: none
export MEMOUT_PER=${MEMOUT_PER-40G}
## The experiments, i.e. data/explanations/<name>/<model>/<dataset>/<tool>/<experiment>.phi.txt,
## and their perturbations epsilon: EPSILON_PERCENTS
SOTA_EXPERIMENTS=()
SOTA_EPSILONS=()
for _p in ${EPSILON_PERCENTS[@]}; do
    SOTA_EXPERIMENTS+=(eps$_p)
    SOTA_EPSILONS+=($(percent_to_fraction $_p))
done
unset _p

## <name> <original sample> -> its index in the dataset of the mode (both 1-based),
## from data/datasets/mode_sample_maps.csv; returns 1 if the dataset lacks the sample
function mode_sample {
    local name=$1
    local orig=$2

    awk -F, -v name=$name -v mode=$MODE -v orig=$orig '
        $1 == name && $2 == mode && $4 == orig { print $3; found = 1; exit }
        END { exit !found }
    ' "$DATA_DIR/datasets/mode_sample_maps.csv"
}
