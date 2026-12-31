#!/usr/bin/env bash
## CAV'27 experiments over all benchmarks and both widths (50x, 200x).
## All jobs (model x variant x experiment) share one GNU parallel queue, so at most
## CPU_PERCENTAGE of the CPUs are busy at any time, as with a single run-experiments.sh call.
## Within a job, the samples are always processed sequentially.
##
## USAGE: ./runme.sh <action> <mode> [--resume] [--suffix=<suffix>] [-n] [-h]
##
## Actions:
##   run            run the experiments of the mode
##   run-verix-plus run VeriX-plus on the mode's models and datasets (SOTA_NAMES in modes.sh: all),
##                  with the mode's timeouts and the perturbations epsilon 1, 0.25 and 0.05 (EPSILON_PERCENTS),
##                  as jobs of the same kind of queue as run (see verix/verix1.sh), with Marabou built without
##                  Gurobi (as in the image docker/cav27/verix):
##                  data/explanations/<name>/<width>x<depth>/<dataset>/verix/eps{100,25,5}.phi.txt;
##                  also on the CNN models of the mode (SOTA_CNN_TOOLS in modes.sh), as for ours:
##                  data/explanations/<name>/cnn/<id>/<dataset>/verix/eps{100,25,5}.phi.txt
##   run-cora       as run-verix-plus, for CORA (neuralNetwork/explain, abstract+refine, see cora/cora1.sh):
##                  the compiled application on the MATLAB Runtime (CORA_BIN, of cora/build.sh, e.g. in the image
##                  docker/cav27/cora, also on CSCS Eiger, see its README.md), or MATLAB:
##                  data/explanations/<name>/<width>x<depth>/<dataset>/cora/eps{100,25,5}.phi.txt,
##                  and data/explanations/<name>/cnn/<id>/<dataset>/cora/eps{100,25,5}.phi.txt
##   run-sota       the jobs of all the other tools (the state of the art, SOTA_TOOLS: run-verix-plus and run-cora)
##                  in one queue; each tool must be able to run (as for its own action), i.e. both installed in one
##                  environment; the images have one tool each (docker/cav27/verix VeriX-plus, docker/cav27/cora
##                  CORA): with them, run run-verix-plus and run-cora each in its own image
##   collect-stats  collect the stats of the mode's finished experiments with collect_stats.sh,
##                  one file per benchmark (50x and 200x): <STATS_DIR>/<mode>/<name>.txt,
##                  and of the CNN models: <STATS_DIR>/<mode>/<name>_cnn.txt;
##                  only naive/guide-all/fix-all/hybrid and the itp experiments (see STATS_FILTER)
##   plot-performance
##                  plot the PAR-2 per model of the collected stats with plot_fc_stats.py
##                  and, of the CNN models, plot_cnn_stats.py:
##                  data/output/cav27/<mode>/fig-*.pdf, with the tables as
##                  data/output/cav27/<mode>/fig-5-performance-plots_<name>.csv and
##                  data/output/cav27/<mode>/fig-9_CNN_performance-plots_<name>_cnn.csv (run collect-stats first);
##                  and the comparison with plot_compare_with_sota.py:
##                  ours, VeriX-plus and CORA at every epsilon (ours only without the results of run-verix-plus and
##                  run-cora of the mode; with them, also their run times as
##                  data/output/cav27/<mode>/fig-8_comparison-plots_<name>[200]_{verix,cora}.csv)
##   interpret      make the interpretation figures from the mode's explanations, ours next to VeriX-plus and CORA
##                  per epsilon in Figs. 6 and 7, with
##                  lib/interpret_norm.sh (Fig. 7, mnist), lib/interpret_diam.sh (Fig. 11, heart_attack and adult),
##                  lib/interpret_variants.sh (Fig. 6, heart_attack and adult)
##                  and lib/interpret_ucore.sh (Fig. 10, heart_attack):
##                  data/output/cav27/<mode>/* (after run, run-verix-plus and run-cora)
##   relaxed-features
##                  the relaxed features of the mode's explanations of run-verix-plus, run-cora and of ours as in Fig. 8
##                  (naive/guide-all/fix-all/hybrid, itp_aweak_bstrong), with relaxed_features.py:
##                  the features not fixed to the value of the sample, the mean Linf diameter and inner and
##                  outer widths of the features within [0,1] (of the largest Linf ball around the sample, of
##                  the axis-parallel segments through the sample, of the projections),
##                  of the convex explanations, with the counts of the convex and the non-convex ones,
##                  as data/output/cav27/<mode>/table-relaxed_<name>[200|_cnn].{csv,tex} (see table_relaxed.py),
##                  all of them in data/output/cav27/<mode>/table-relaxed.pdf (if pdflatex, tables_relaxed.tex);
##                  the outer widths of the non-interval explanations (ours) only of the models of OUTER_FILTER;
##                  only the models up to the depth RELAXED_MAX_DEPTH, and the CNN models (ours and SOTA_CNN_TOOLS)
##                  up to RELAXED_MAX_CNN_DEPTH, without the expensive ones of is_relaxed_cnn_excluded (modes.sh);
##                  the results per explanation are kept in <STATS_DIR>/<mode>/relaxed/ (until they or
##                  relaxed_features.py change)
##   archive        rename the results of the mode, so that the next run starts afresh (the directories are made
##                  again): data/output/cav27/<mode>, data/logs/cav27/<mode> and <STATS_DIR>/<mode> to
##                  <mode>_<archive>, and the dataset directories of the mode in data/explanations (e.g.
##                  .../s100_scaled_long, s100_scaled in full; of all the tools) to <dataset>_cav27_<archive>, in the
##                  physical directory of data/explanations (it may be a symlink); <archive> is <n>_<commit>[_<suffix>]:
##                  <n> one more than of the mode's previous archives (1 if none), the commit of the run (of its
##                  logs, otherwise the current one, with -dirty for uncommitted changes); nothing if any new
##                  name exists; only once the jobs of the mode have finished
##
## To compare the tables of plot-performance of two runs (e.g. of two engines), also per method:
##   ./compare_performance.py <new output dir> <old output dir>   # e.g. two data/output/cav27/<mode>/
##
## Modes (see lib/modes.sh):
##   In every mode but smoke, run also runs the unsat cores of interpolants 'itp aweak, bstrong; ucore min'
##   (ucore_min_itp_aweak_bstrong) of heart_attack 50x1, naive and fix-all, as jobs of the queue,
##   with the timeout per explanation 20m
##   smoke     dataset <name>_s100_scaled_smoke.csv (the important samples);
##             50x1-50x4 only, without cifar and gtsrb, guide-all/fix-all/hybrid,
##             itp_aweak_bstrong (the interpolation algorithms of Fig. 6 of fix-all of heart_attack and adult 50x1),
##             timeout per explanation 1m (tabular) or 5m (mnist)
##   short     as long, but dataset <name>_s100_scaled_short.csv (8 samples, the first 8 of long)
##             and timeouts per explanation 200s (tabular), 300s (mnist), 400s (cifar) and 600s (gtsrb)
##   long      dataset <name>_s100_scaled_long.csv (20 samples: those of short, then 12 more);
##             50x: everything, 200x: itp_aweak_bstrong only
##   full      dataset <name>_s100_scaled.csv (100 samples); everything
## smoke, short and long leave out the deep models where naive or guide-all mostly times out.
## CNN (ONNX) models, as jobs of the same queue, in every mode (see CNN_* in lib/modes.sh):
##   mnist, cifar and gtsrb (smoke: mnist only), models/<name>/cnn/{NS,NAB}1-6.onnx
##   (smoke: only NS1 and NAB1), and in long and full also {S,AB}1-6.onnx,
##   naive/guide-all/fix-all/hybrid (smoke: no naive),
##   itp_aweak_bstrong; the dataset and the timeouts of the mode, as for the .nnet models.
##   The results go to data/explanations/<name>/cnn/<id>/<dataset>/<variant>/.
##   The other tools (SOTA_CNN_TOOLS: VeriX-plus and CORA) run on the same CNN models (variant: the tool).
## The results go to data/explanations/<name>/<width>x<depth>/<dataset>/<variant>/,
## e.g. s100_scaled_short. The smaller datasets, the maps of their samples to the original ones
## (data/datasets/mode_sample_maps.csv) and their neuron activations are made by make_mode_datasets.py.
##
## Options:
##   --resume  run: skip the jobs of the previous run of the same mode (in its joblog: finished, or failed)
##   --resume-failed
##             run: as --resume, but also rerun the failed jobs (from scratch, in the same joblog)
##   -n        dry run - only print the jobs and the worst-case estimate; with --resume(-failed), the state of the
##             previous run of run: its finished, failed and remaining jobs
##   -l        only list the jobs, longest first: their worst-case seconds, ids, timeouts per sample in seconds
##             and models, tab-separated (for runme_distributed.sh)
##   --tables-only
##             relaxed-features: only write the tables from the results already analyzed, without the others
##   --suffix=<suffix>
##             archive: the suffix of the archive (default: none)
##   --only-remove-outputs
##             run, run-verix-plus, run-cora, run-sota: do not run the jobs (of FILTER), only remove their files of a
##             previous run, so that none of its results count until they run again (mainly for
##             runme_distributed.sh --overwrite; each job also removes its own files when it starts)
##   -h        display this help and exit
##
## Env. variables (all optional):
##   CPU_PERCENTAGE    percentage of CPUs to use (default: 80)
##   CPUS              CPUs to take the percentage of (default: SLURM_CPUS_PER_TASK or all CPU threads)
##   EXPERIMENTS_SPEC  experiments collection of 'everything' (default: cav27)
##   VARIANTS_SPEC     variants collection of 'everything' (default: cav27)
##   FILTER            regex over '<name>/<width>x<idx>/<variant>/<experiment>' job identifiers
##   LOG_DIR           directory for the job list and the joblog (default: data/logs/cav27/<mode>, and with
##                     FILTER its subdirectory named after it, e.g. filter-mnist_50x1 with the regex in filter.txt,
##                     so that batches by FILTER running at the same time have their own joblog and --resume);
##                     if set, it must differ between instances running at the same time
##   STATS_DIR         collect-stats, plot-performance, relaxed-features: directory of the stats files (default: ./stats/cav27)
##   STATS_FILTER      collect-stats: regex over the job identifiers of the jobs to collect
##                     (default in modes.sh: naive/guide-all/fix-all/hybrid, itp_* experiments)
##   CHECK_TERMS=1     collect-stats: also count the terms of the explanations and check them against the stats of
##                     the engine (slow on large explanation files; see collect_stats.sh)
##   PYTHON            plot-performance: Python with matplotlib and pandas
##                     (default: venv/bin/python of the repository, see requirements.txt)
##   DRY_RUN=1         same as -n
##   MEMOUT_PER        run-verix-plus, run-cora: the memory limit per explanation (default: 40G, see lib/modes.sh;
##                     empty: none); an explanation above it is killed, as at its timeout (see lib/memout.sh)
##   VERIX_DIR         run-verix-plus: VeriX-plus (default: ~/VeriX-plus)
##   VERIX_ORDER       run-verix-plus: the traversal order of VeriX-plus (default: bounds, as the fastest
##                     configuration of its paper; e.g. random, with the seed 0 of VeriX)
##   CORA_BIN          run-cora: the compiled CORA application, run_cora_explain_dataset.sh (set in its image;
##                     default: docker/cav27/cora/cora_explain/run_cora_explain_dataset.sh of cora/build.sh
##                     if it exists; if set empty, MATLAB runs CORA, which is meant for debugging single jobs)
##   MCR_ROOT          run-cora with CORA_BIN: the MATLAB Runtime (set in its image;
##                     default: the installation of the matlab in PATH)
##   CORA_DIR          run-cora: CORA with docker/cav27/cora/cora-explain.patch (required without CORA_BIN)
##   MATLAB            run-cora without CORA_BIN: MATLAB (default: matlab)
##                     (see cora/backend)
##   CORA_PIN          run-cora: if 0, do not pin each job to its own CPU (see cora/cora1.sh)
##   (run-sota takes the variables of run-verix-plus and run-cora)
##   OUTER_FILTER      relaxed-features: regex over '<name>/<width>x<idx>/' (and '<name>/cnn/<id>/') of the models
##                     whose non-interval explanations (ours) get the outer widths, by two linear programs per
##                     feature, e.g. '^(heart_attack|obesity|adult)/|^mnist/50x[14]/' (default: empty, none)
##   RELAXED_MAX_DEPTH relaxed-features: the largest depth of the models (default by the mode: full 8, long 6,
##                     short and smoke 4)
##   RELAXED_MAX_CNN_DEPTH
##                     relaxed-features: the largest depth of the CNN models (default by the mode: smoke 1, else 2)
##   RELAXED_MEMFREE   relaxed-features: start a job only with this much memory free, and put the youngest one back
##                     to the queue below its half (GNU parallel --memfree; default: 16G)
##   WRAPPER           if set, submit this script through it (e.g. sbatch.sh) instead of running it;
##                     runme_distributed.sh submits a whole mode as batches of whole models that fill the nodes

(( ${BASH_VERSINFO[0]} >= 4 )) || {
    printf "Bash >= 4 is required, got %s. Run it e.g. with /opt/homebrew/bin/bash.\n" "$BASH_VERSION" >&2
    exit 1
}

## GNU parallel runs the jobs with its own choice of shell (e.g. $SHELL, the old /bin/bash of macOS),
## and they use $BASH, so make it run them with this bash
export PARALLEL_SHELL=$BASH

SCRIPT=$(realpath "$0")
CAV_DIR=$(dirname "$SCRIPT")
export SCRIPTS_DIR=$(dirname "$CAV_DIR")
export DATA_DIR=$(dirname "$SCRIPTS_DIR")

## Resubmit through the wrapper, so that all jobs share one allocation
[[ -n $WRAPPER ]] && exec env -u WRAPPER $WRAPPER "$SCRIPT" "$@"

function usage {
    ## The header comment, up to the first line that is not a '##' comment
    awk 'NR > 1 && !/^##/ { exit } /^##/ { sub(/^## ?/, ""); print }' "$SCRIPT"

    [[ -n $1 ]] && exit $1
}

[[ -z $PYTHON ]] && {
    command -v python3 >/dev/null && PYTHON=python3
}
export PYTHON

source "$CAV_DIR/lib/modes.sh"
source "$CAV_DIR/lib/commit.sh"

ACTIONS=(run collect-stats plot-performance interpret run-verix-plus run-cora run-sota relaxed-features archive)

ACTION=
MODE=
RESUME=0
for arg; do
    case $arg in
    --resume)
        RESUME=1
        ;;
    --resume-failed)
        RESUME=2
        ;;
    -n)
        DRY_RUN=1
        ;;
    -l)
        LIST_JOBS=1
        ;;
    --tables-only)
        TABLES_ONLY=1
        ;;
    --suffix=*)
        ARCHIVE_SUFFIX=${arg#--suffix=}
        ;;
    --only-remove-outputs)
        REMOVE_OUTPUTS=1
        ;;
    -h|--help)
        usage 0
        ;;
    -*)
        printf "Unrecognized option: %s\n\n" "$arg" >&2
        usage 1 >&2
        ;;
    *)
        if [[ -z $ACTION ]]; then
            ACTION=$arg
        elif [[ -z $MODE ]]; then
            MODE=$arg
        else
            printf "Additional argument: %s\n\n" "$arg" >&2
            usage 1 >&2
        fi
        ;;
    esac
done

[[ -n $ACTION && -n $MODE ]] || {
    printf "Expected an action and a mode.\n\n" >&2
    usage 1 >&2
}

[[ " ${ACTIONS[*]} " == *" $ACTION "* ]] || {
    printf "Unrecognized action: %s (expected one of: %s)\n\n" "$ACTION" "${ACTIONS[*]}" >&2
    usage 1 >&2
}

[[ " ${MODES[*]} " == *" $MODE "* ]] || {
    printf "Unrecognized mode: %s (expected one of: %s)\n\n" "$MODE" "${MODES[*]}" >&2
    usage 1 >&2
}

[[ $TABLES_ONLY == 1 && $ACTION != relaxed-features ]] &&
    printf "WARNING: --tables-only has no effect on %s\n" "$ACTION" >&2
[[ -n $ARCHIVE_SUFFIX && $ACTION != archive ]] &&
    printf "WARNING: --suffix has no effect on %s\n" "$ACTION" >&2
[[ $REMOVE_OUTPUTS == 1 && ! $ACTION =~ ^run(-verix-plus|-cora|-sota)?$ ]] && {
    printf "WARNING: --only-remove-outputs has no effect on %s\n" "$ACTION" >&2
    REMOVE_OUTPUTS=
}
[[ $ARCHIVE_SUFFIX == */* ]] && {
    printf "The suffix must not contain a slash: %s\n" "$ARCHIVE_SUFFIX" >&2
    exit 1
}

## The other tools (the state of the art), their results in the variant of the tool, with their labels
## in the figures and tables
SOTA_TOOLS=(verix cora)
declare -A SOTA_TOOL_LABELS=([verix]=VeriX+ [cora]=CORA)
## The tools whose jobs the action runs (none for the actions of ours)
case $ACTION in
run-verix-plus) ACTION_TOOLS=(verix) ;;
run-cora)       ACTION_TOOLS=(cora) ;;
run-sota)       ACTION_TOOLS=("${SOTA_TOOLS[@]}") ;;
*)              ACTION_TOOLS=() ;;
esac

export CPU_PERCENTAGE=${CPU_PERCENTAGE:-80}

export EXPERIMENTS_SPEC=${EXPERIMENTS_SPEC:-cav27}
export VARIANTS_SPEC=${VARIANTS_SPEC:-cav27}

source "$SCRIPTS_DIR/lib/run"

read_experiments_spec "$EXPERIMENTS_SPEC" || exit $?
read_variants_spec "$VARIANTS_SPEC" || exit $?
ALL_EXPERIMENTS=("${EXPERIMENT_NAMES[@]}")
ALL_VARIANTS=("${VARIANT_NAMES[@]}")

function to_secs {
    local t=$1
    case $t in
    *h) printf "%d" $(( ${t%h}*3600 )) ;;
    *m) printf "%d" $(( ${t%m}*60 )) ;;
    *s) printf "%d" ${t%s} ;;
    *)  printf "%d" $t ;;
    esac
}

## <file> -> a new temporary file next to it, with the permissions of a new file (mktemp makes it 0600),
## to be moved over it by `mv -f` when written: rewriting the file in place may leave the tail of its older,
## longer version (seen on CSCS, whose /users and $SCRATCH are VAST over NFS)
function new_file_for {
    local tmp
    tmp=$(mktemp "$1.XXXXXX") && chmod $(printf %o $(( 0666 & ~0$(umask) ))) "$tmp" || return 1
    printf "%s" "$tmp"
}
export -f new_file_for

## <name> <dataset file> -> the directory of the results of the dataset, as named by run1.sh:
## the dataset without the "<name>_" prefix, e.g. s100_scaled_short
function dataset_dir {
    local name=$1
    local dataset=$(basename "$2" .csv)

    printf "%s" "${dataset#${name}_}"
}

## <n samples> <timeout per> [<variant>] -> the worst-case seconds of a job, if every explanation times out:
## spexplain stops each explanation by itself (--time-limit-per), VeriX-plus is killed at the timeout,
## CORA (the variant cora) also runs the warm-up (one more explanation) and starts the MATLAB Runtime
## (see cora/cora1.sh)
function job_worst_secs {
    local n_samples=$1
    local timeout_secs=$(to_secs $2)
    local variant=$3

    if [[ $variant == cora ]]; then
        printf "%d" $(( ($n_samples + 1)*$timeout_secs + 300 ))
    else
        printf "%d" $(( $n_samples * $timeout_secs ))
    fi
}

## Prints a job of make_jobs: <worst-case secs> <job id> <timeout per> <model> <dataset> <variant>
## <experiment> <strategies> <samples> <benchmark idx> <width> <depth> <variant idx>
function print_job {
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%02d.%04d.%03d.%02d\n" "$@"
}

## Writes the jobs of the mode to JOBS_TMP, one per line, tab-separated:
## <worst-case secs> <job id> <timeout per> <model> <dataset> <variant> <experiment> <strategies>
## <samples> <order: benchmark.width.depth.variant>
## For the other tools (ACTION_TOOLS, e.g. of run-verix-plus), the variant is the tool (e.g. verix), the experiments
## are SOTA_EXPERIMENTS and the strategies are their epsilons.
## The longest jobs go first, so that they do not prolong the end of the run.
function make_jobs {
    local width i name timeout_per dataset n_samples worst_secs
    ## not 'strategies': find_strategies_for_experiment writes through a reference to this name,
    ## and has a local variable of that name itself
    local model model_id depth vidx variant experiment job_id job_strategies job_timeout_per job_worst_secs tidx tool
    for width in ${WIDTHS[@]}; do
        set_mode_for_width $width || continue

        for i in ${!NAMES[@]}; do
            name=${NAMES[$i]}
            mode_includes_benchmark $name || continue
            (( ${#ACTION_TOOLS[@]} )) && [[ " ${SOTA_NAMES[*]} " != *" $name "* ]] && continue

            timeout_per=$(mode_timeout_per $i)
            dataset=$(mode_dataset $name)

            [[ -r $dataset ]] || {
                printf "Cannot read the dataset: %s\n" "$dataset" >&2
                printf "The datasets of the modes are made by %s\n" "$CAV_DIR/make_mode_datasets.py" >&2
                exit 1
            }

            ## The first line is the header
            n_samples=$(( $(awk 'END { print NR }' "$dataset") - 1 ))
            worst_secs=$(job_worst_secs $n_samples $timeout_per)

            for depth in $(model_depths $name); do
                model_id=${width}x$depth
                model="$DATA_DIR/models/$name/${name}_$model_id.nnet"

                [[ -r $model ]] || {
                    printf "Cannot read the model: %s\n" "$model" >&2
                    exit 1
                }

                (( ${#ACTION_TOOLS[@]} )) && {
                    for tidx in ${!ACTION_TOOLS[@]}; do
                        tool=${ACTION_TOOLS[$tidx]}
                        is_excluded $name $width $depth $tool && continue

                        job_worst_secs=$(job_worst_secs $n_samples $timeout_per $tool)
                        for vidx in ${!SOTA_EXPERIMENTS[@]}; do
                            experiment=${SOTA_EXPERIMENTS[$vidx]}
                            job_id="$name/$model_id/$tool/$experiment"
                            [[ -n $FILTER && ! $job_id =~ $FILTER ]] && continue

                            print_job $job_worst_secs "$job_id" $timeout_per "$model" "$dataset" \
                                $tool $experiment ${SOTA_EPSILONS[$vidx]} $n_samples \
                                $i $width $depth $(( $tidx*10 + $vidx ))
                        done
                    done
                    continue
                }

                for vidx in ${!MODE_VARIANTS[@]}; do
                    variant=${MODE_VARIANTS[$vidx]}
                    is_excluded $name $width $depth $variant && continue

                    for experiment in "${MODE_EXPERIMENTS[@]}" $(ucore_experiments $name $width $depth $variant) \
                        $(smoke_itp_experiments $name $width $depth $variant); do
                        job_id="$name/$model_id/$variant/$experiment"
                        [[ -n $FILTER && ! $job_id =~ $FILTER ]] && continue

                        find_strategies_for_experiment $experiment job_strategies

                        job_timeout_per=$timeout_per
                        job_worst_secs=$worst_secs
                        is_ucore_experiment $experiment && {
                            job_timeout_per=$(mode_ucore_timeout_per)
                            job_worst_secs=$(job_worst_secs $n_samples $job_timeout_per)
                        }

                        print_job $job_worst_secs "$job_id" $job_timeout_per "$model" "$dataset" \
                            $variant $experiment "$job_strategies" $n_samples \
                            $i $width $depth $vidx
                    done
                done
            done
        done
    done >"$JOBS_TMP.unsorted"

    make_cnn_jobs >>"$JOBS_TMP.unsorted"

    sort -s -t$'\t' -k1,1nr "$JOBS_TMP.unsorted" >"$JOBS_TMP"
}

## As make_jobs, for the CNN (ONNX) models (CNN_* in modes.sh), to stdout. The job id is
## <name>/<id>/<variant>/<experiment>, e.g. mnist/NAB1/hybrid/itp_aweak_bstrong, and in the order,
## the width is 0 and the depth is <family index>*10 + <depth>
function make_cnn_jobs {
    set_cnn_mode

    local i name timeout_per dataset n_samples worst_secs
    local fidx family depth model_id model vidx variant experiment job_id job_strategies tidx tool tool_worst_secs
    for name in ${CNN_NAMES[@]}; do
        mode_includes_benchmark $name || continue
        (( ${#ACTION_TOOLS[@]} )) && [[ " ${SOTA_NAMES[*]} " != *" $name "* ]] && continue

        for i in ${!NAMES[@]}; do
            [[ ${NAMES[$i]} == $name ]] && break
        done

        timeout_per=$(mode_timeout_per $i)
        dataset=$(mode_dataset $name)

        [[ -r $dataset ]] || {
            printf "Cannot read the dataset: %s\n" "$dataset" >&2
            printf "The datasets of the modes are made by %s\n" "$CAV_DIR/make_mode_datasets.py" >&2
            exit 1
        }

        ## The first line is the header
        n_samples=$(( $(awk 'END { print NR }' "$dataset") - 1 ))
        worst_secs=$(job_worst_secs $n_samples $timeout_per)

        for fidx in ${!CNN_FAMILIES[@]}; do
            family=${CNN_FAMILIES[$fidx]}
            for depth in ${CNN_DEPTHS[@]}; do
                model_id=$family$depth
                model="$DATA_DIR/models/$name/$CNN_MODEL_SET/$model_id.onnx"

                [[ -r $model ]] || {
                    printf "Cannot read the model: %s\n" "$model" >&2
                    exit 1
                }

                ## The other tools (as in make_jobs), only those that run on the CNN models
                (( ${#ACTION_TOOLS[@]} )) && {
                    for tidx in ${!ACTION_TOOLS[@]}; do
                        tool=${ACTION_TOOLS[$tidx]}
                        [[ " ${SOTA_CNN_TOOLS[*]} " == *" $tool "* ]] || continue
                        is_cnn_excluded $name $family $depth $tool && continue

                        tool_worst_secs=$(job_worst_secs $n_samples $timeout_per $tool)
                        for vidx in ${!SOTA_EXPERIMENTS[@]}; do
                            experiment=${SOTA_EXPERIMENTS[$vidx]}
                            job_id="$name/$model_id/$tool/$experiment"
                            [[ -n $FILTER && ! $job_id =~ $FILTER ]] && continue

                            print_job $tool_worst_secs "$job_id" $timeout_per "$model" "$dataset" \
                                $tool $experiment ${SOTA_EPSILONS[$vidx]} $n_samples \
                                $i 0 $(( $fidx*10 + $depth )) $(( $tidx*10 + $vidx ))
                        done
                    done
                    continue
                }

                for vidx in ${!MODE_CNN_VARIANTS[@]}; do
                    variant=${MODE_CNN_VARIANTS[$vidx]}
                    is_cnn_excluded $name $family $depth $variant && continue

                    for experiment in "${MODE_CNN_EXPERIMENTS[@]}"; do
                        job_id="$name/$model_id/$variant/$experiment"
                        [[ -n $FILTER && ! $job_id =~ $FILTER ]] && continue

                        find_strategies_for_experiment $experiment job_strategies

                        printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%02d.%04d.%03d.%02d\n" \
                            $worst_secs "$job_id" $timeout_per "$model" "$dataset" \
                            $variant $experiment "$job_strategies" $n_samples \
                            $i 0 $(( $fidx*10 + $depth )) $vidx
                    done
                done
            done
        done
    done
}

JOBS_TMP=$(mktemp)
trap 'rm -f "$JOBS_TMP" "$JOBS_TMP.unsorted"' EXIT

make_jobs || exit $?

N_JOBS=$(wc -l <"$JOBS_TMP")
(( $N_JOBS )) || {
    printf "Nothing to run.\n" >&2
    exit 1
}

[[ $LIST_JOBS == 1 ]] && {
    while IFS=$'\t' read -r worst_secs job_id timeout_per model _; do
        printf "%s\t%s\t%s\t%s\n" $worst_secs "$job_id" $(to_secs $timeout_per) "$model"
    done <"$JOBS_TMP"
    exit 0
}

if [[ -z $CPUS ]]; then
    if [[ -n $SLURM_CPUS_PER_TASK ]]; then
        CPUS=$SLURM_CPUS_PER_TASK
    else
        CPUS=$(parallel --number-of-threads)
    fi
fi
SLOTS=$(( ($CPUS*$CPU_PERCENTAGE + 50)/100 ))
(( $SLOTS >= 1 )) || SLOTS=1

## Warns if this process may use fewer CPUs (nproc: those of its affinity, e.g. of a Slurm step) than the jobs
## running at once: they would share them, and every timeout per sample (wall-clock) would come earlier
function check_cpus {
    local usable=$(nproc)
    (( $usable >= $SLOTS )) && return 0
    printf "WARNING: %d jobs at once, but only %d CPUs usable here (nproc), e.g. a Slurm step with fewer CPUs than the node\n\n" \
        $SLOTS $usable >&2
}

printf "Action:      %s\n" "$ACTION"
printf "Mode:        %s\n" "$MODE"
if (( ${#ACTION_TOOLS[@]} )); then
    printf "Tools:       %s\n" "$(for tool in ${ACTION_TOOLS[@]}; do printf "%s\n" ${SOTA_TOOL_LABELS[$tool]}; done | paste -sd" ")"
    printf "Benchmarks:  %s\n" "${SOTA_NAMES[*]}"
    printf "Epsilons:    %s\n" "${SOTA_EPSILONS[*]}"
    printf "Memout per:  %s\n" "${MEMOUT_PER:-none}"
    ## The default as in verix/verix1.py
    [[ " ${ACTION_TOOLS[*]} " == *" verix "* ]] && printf "Order:       %s\n" "${VERIX_ORDER:-bounds}"
else
    printf "Experiments: %s\n" "$EXPERIMENTS_SPEC"
    printf "Variants:    %s\n" "$VARIANTS_SPEC"
fi
[[ -n $FILTER ]] && printf "Filter:      %s\n" "$FILTER"
printf "\n"

########################################################################
## run

## Per benchmark and width, and the worst case if every explanation hit the timeout.
## The wall time simulates the queue: the longest jobs first, each to the first free slot.
function print_estimate {
    awk -F'\t' -v slots=$SLOTS '
    function dur(s) { return sprintf("%dh %02dm", int(s/3600), int(s%3600/60)) }
    {
        split($2, id, "/")
        ## The CNN models have no width
        if (index(id[2], "x")) group = id[1] " " substr(id[2], 1, index(id[2], "x"))
        else group = id[1] " cnn"
        if (!(group in jobs)) order[++n_groups] = group
        jobs[group]++
        expl[group] += $9
        tout[group] = $3

        m = 1
        for (i = 2; i <= slots; i++) if (load[i] < load[m]) m = i
        load[m] += $1
        total += $1
        n_jobs++
        n_expl += $9
        if ($1 > longest) longest = $1
    }
    END {
        printf "%-18s %6s %13s %12s\n", "benchmark", "jobs", "explanations", "timeout/per"
        for (g = 1; g <= n_groups; g++) {
            printf "%-18s %6d %13d %12s\n", order[g], jobs[order[g]], expl[order[g]], tout[order[g]]
        }
        for (i = 1; i <= slots; i++) if (load[i] > wall) wall = load[i]
        printf "%-18s %6d %13d\n\n", "total", n_jobs, n_expl
#        printf "Worst case (every explanation times out):\n"
#        printf "  CPU time:     %s\n", dur(total)
#        printf "  longest job:  %s\n", dur(longest)
#        printf "  wall time:    %s\n\n", dur(wall)
    }' "$JOBS_TMP"
}

## <activations dir> <file> -> the neuron activations of the original dataset (<name>_s100_scaled.csv) of a model,
## in <activations dir>/s100_scaled/ (as those of the smaller datasets in s100_scaled_<mode>/)
function original_activations {
    printf "%s" "$1/s100_scaled/$2"
}

## The neuron activations are indexed by the samples of the dataset, so the smaller datasets
## need their own (see run1.sh); without them, run1.sh would use those of the original dataset.
## Without any activations of a model, only the variants that take them (e.g. hybrid) need them.
## Of the CNN models, it only warns about the missing ones
function check_activations {
    local missing=() missing_models=()
    local model dataset variant name activations_dir file activations variant_options
    while IFS=$'\t' read -r model dataset variant; do
        [[ $model == *.onnx ]] && {
            name=$(basename "$(dirname "$(dirname "$model")")")
            activations_dir="$DATA_DIR/neuron_activations/$name/$CNN_MODEL_SET"
            file=$(basename "$model" .onnx).txt
            if [[ $(dataset_dir $name "$dataset") == s100_scaled ]]; then
                activations=$(original_activations "$activations_dir" $file)
            else
                activations="$activations_dir/$(dataset_dir $name "$dataset")/$file"
            fi
            [[ -r $activations ]] || printf "WARNING: neuron activations not found: %s\n" "$activations" >&2
            continue
        }

        name=$(basename "$(dirname "$model")")
        activations_dir="$DATA_DIR/neuron_activations/$name"
        file=$(basename "$model" .nnet).txt
        activations=$(original_activations "$activations_dir" $file)
        [[ -r $activations ]] || {
            maybe_find_options_for_variant "$variant" variant_options
            ## The variant takes them by an empty placeholder that run1.sh fills
            [[ $variant_options =~ -sample-neuron-activations=\"\" ]] && missing_models+=("$activations_dir/s100_scaled/$file")
            continue
        }
        [[ $(dataset_dir $name "$dataset") == s100_scaled ]] && continue

        activations="$activations_dir/$(dataset_dir $name "$dataset")/$file"
        [[ -r $activations ]] || missing+=("$activations")
    done < <(cut -f4,5,6 "$JOBS_TMP" | sort -u)

    (( ${#missing[@]} + ${#missing_models[@]} )) || return 0

    (( ${#missing_models[@]} )) && {
        printf "Missing neuron activations of the models (taken by the variants, e.g. hybrid):\n" >&2
        printf "  %s\n" "${missing_models[@]}" | sort -u >&2
    }
    (( ${#missing[@]} )) && {
        printf "Missing neuron activations of the dataset:\n" >&2
        printf "  %s\n" "${missing[@]}" >&2
        printf "They are made by %s\n" "$CAV_DIR/make_mode_datasets.py" >&2
    }
    return 1
}

## One job of the run action, or of the other tools (the variant verix or cora, the strategies are the epsilon)
function run_job {
    local job_id="$1"
    local timeout_per=$2
    local model="$3"
    local dataset="$4"
    local variant=$5
    local experiment=$6
    local strategies="$7"

    printf "Running: %s\n" "$job_id"

    if [[ $variant == verix ]]; then
        TIMEOUT_PER=$timeout_per \
            "$BASH" "$SCRIPTS_DIR/cav27/verix/verix1.sh" "$model" "$dataset" $strategies $experiment
    elif [[ $variant == cora ]]; then
        TIMEOUT_PER=$timeout_per \
            "$BASH" "$SCRIPTS_DIR/cav27/cora/cora1.sh" "$model" "$dataset" $strategies $experiment
    else
        ## The unsat cores of interpolants (see UCORE_EXPERIMENTS in modes.sh) need OpenSMT
        local options=$OPTIONS
        [[ $experiment == ucore_* ]] && options+=" -V opensmt"
        ## Within the box around the sample: <experiment>_eps<percent> (not in spec/experiments/cav27, e.g. of 'all')
        [[ $experiment =~ _eps([0-9.]+)$ ]] &&
            options+=" --domain-epsilon $(awk -v p=${BASH_REMATCH[1]} 'BEGIN { print p/100 }')"

        ## ONNX models carry no input domain
        local domain_min= domain_max=
        [[ $model == *.onnx ]] && domain_min=$CNN_DOMAIN_MIN domain_max=$CNN_DOMAIN_MAX
        VARIANT=$variant TIMEOUT_PER=$timeout_per OPTIONS=$options DOMAIN_MIN=$domain_min DOMAIN_MAX=$domain_max \
            "$BASH" "$SCRIPTS_DIR/run1.sh" "$model" "$dataset" "$strategies" $experiment
    fi

    case $? in
    0)
        printf "Finished: %s\n" "$job_id"
        return 0
        ;;
    $TIMEOUT_STATUS)
        printf "Timeout: %s\n" "$job_id"
        return 0
        ;;
    *)
        printf "%s failed!\n" "$job_id" >&2
        return 1
        ;;
    esac
}
export -f run_job

function action_run {
    printf "Parallel:    %d jobs at once (%s%% of %d CPUs)\n\n" $SLOTS $CPU_PERCENTAGE $CPUS
    check_cpus

    print_estimate
    check_activations || exit 1

    run_jobs "${LOG_DIR:-$DATA_DIR/logs/cav27/$MODE}"
}

## <log dir> -> the name of its subdirectory for FILTER: the regex with the other characters than [A-Za-z0-9.-]
## replaced by '_', e.g. '^mnist/50x[13]/' -> filter-mnist_50x_13; with a hash of the regex if the name is long,
## or if it is already used by another regex (its filter.txt)
function filter_dir_name {
    local log_dir="$1"
    local name=$(sed 's/[^A-Za-z0-9.-]\+/_/g; s/^_//; s/_$//' <<<"$FILTER")
    local hash=$(printf %s "$FILTER" | md5sum | cut -c1-8)

    if (( ${#name} > 60 )); then
        name="${name:0:50}-$hash"
    elif [[ -r $log_dir/filter-$name/filter.txt && $(<"$log_dir/filter-$name/filter.txt") != "$FILTER" ]]; then
        name+="-$hash"
    fi
    printf "filter-%s" "$name"
}

## <log dir> -> the state of the previous run in it, by its joblog, where Seq is the line in jobs.txt:
## the finished jobs, the failed ones (which --resume does not rerun), and the remaining ones
## (not started, or killed with the whole run, e.g. at the time limit of the allocation)
function print_resume_state {
    local log_dir="$1"
    local joblog="$log_dir/joblog.txt"

    [[ -e $log_dir/jobs.txt ]] || {
        printf "No previous run in %s\n" "$log_dir"
        printf "Finished:  0\nFailed:    0\nRemaining: %d\n" $N_JOBS
        return 0
    }
    cmp -s "$JOBS_TMP" "$log_dir/jobs.txt" || {
        printf "Cannot resume: the jobs differ from those of the previous run in %s\n" "$log_dir/jobs.txt" >&2
        exit 1
    }

    printf "DRY RUN - the state of the previous run in %s:\n" "$log_dir"
    ## <state> <job id>, in the order of jobs.txt
    local states=$(awk -F'\t' '
        NR == FNR { if (FNR > 1) state[$1] = ($7 == 0 && $8 == 0) ? "finished" : "failed"; next }
        { print (FNR in state ? state[FNR] : "remaining") "\t" $2 }
    ' "$joblog" "$log_dir/jobs.txt" 2>/dev/null || cut -f2 "$log_dir/jobs.txt" | sed 's/^/remaining\t/')

    local n_finished=$(grep -c '^finished' <<<"$states")
    local n_failed=$(grep -c '^failed' <<<"$states")
    local n_remaining=$(grep -c '^remaining' <<<"$states")
    printf "Finished:  %d\n" $n_finished
    printf "Failed:    %d" $n_failed
    (( $n_failed )) && printf " (--resume does not rerun them, --resume-failed does)"
    printf "\nRemaining: %d" $n_remaining
    (( $n_remaining )) && printf " (not started or killed; --resume runs them, from scratch)"
    printf "\n"

    (( $n_failed )) && printf "\nFailed jobs:\n%s\n" "$(grep '^failed' <<<"$states" | cut -f2 | sed 's/^/  /')"
    (( $n_remaining )) && printf "\nRemaining jobs:\n%s\n" "$(grep '^remaining' <<<"$states" | cut -f2 | sed 's/^/  /')"
    return 0
}

## <model> <dataset> <variant> -> the directory of the explanations of a job (as set_output_dir_from_model_dataset of
## ../lib/run), e.g. data/explanations/mnist/50x1/s100_scaled_long/naive for data/models/mnist/mnist_50x1.nnet
function explanations_dir {
    local name=$(basename "$(dirname "$2")")
    local dir=${1/\/models\//\/explanations\/}
    dir="${dir%.*}/$(basename "$2" .csv)"
    dir=${dir//\/${name}_/\/}
    dir=${dir//\/${name}-/\/}
    printf "%s/%s" "$dir" "$3"
}

## Runs all jobs in one GNU parallel queue, with the job list and the joblog in <log dir>
function run_jobs {
    local log_dir="$1"
    ## Batches by FILTER (e.g. running at the same time on a cluster) each have their own job list and joblog,
    ## named after the FILTER, and --resume with the same FILTER finds them
    [[ -z $LOG_DIR && -n $FILTER ]] && log_dir+="/$(filter_dir_name "$log_dir")"

    [[ $DRY_RUN == 1 ]] && {
        (( $RESUME )) && {
            print_resume_state "$log_dir"
            exit 0
        }
        printf "DRY RUN - the longest jobs, in the order they would start:\n"
        cut -f2-3,9 "$JOBS_TMP" | head -20 | column -t
        (( $N_JOBS > 20 )) && printf "... (%d more)\n" $(( $N_JOBS - 20 ))
        exit 0
    }

    local joblog="$log_dir/joblog.txt"
    mkdir -p "$log_dir" || exit 1

    ## The explanation directories of the jobs, one by one: the jobs creating them at once may fail on their shared
    ## parents on NFS (e.g. "mkdir: Already exists" on CSCS)
    local model dataset variant
    while IFS=$'\t' read -r model dataset variant; do
        mkdir -p "$(explanations_dir "$model" "$dataset" $variant)" || exit 1
    done < <(cut -f4-6 "$JOBS_TMP" | sort -u)
    [[ -z $LOG_DIR && -n $FILTER ]] && printf "%s\n" "$FILTER" >"$log_dir/filter.txt"
    ## For the name of the archive (see action_archive)
    (( $RESUME )) || printf "%s\n" "$(current_commit)" >"$log_dir/commit.txt"

    local parallel_opts=(--jobs $SLOTS --line-buffer --colsep '\t' --joblog "$joblog")

    if (( $RESUME )); then
        ## GNU parallel resumes by the job numbers, so the job list must be the same
        [[ ! -e $log_dir/jobs.txt ]] || cmp -s "$JOBS_TMP" "$log_dir/jobs.txt" || {
            printf "Cannot resume: the jobs differ from those of the previous run in %s\n" "$log_dir/jobs.txt" >&2
            exit 1
        }
        (( $RESUME == 2 )) && parallel_opts+=(--resume-failed) || parallel_opts+=(--resume)
    elif [[ -e $joblog ]]; then
        mv "$joblog" "$log_dir/joblog.$(date +%Y%m%d_%H%M%S).txt"
    fi
    cp "$JOBS_TMP" "$log_dir/jobs.txt"

    ## The smoke test is to find problems, so stop at the first one
    if is_smoke_mode; then
        parallel_opts+=(--halt soon,fail=1)
    else
        parallel_opts+=(--halt never)
    fi

    printf "Jobs:   %s\nJoblog: %s\n\n" "$log_dir/jobs.txt" "$joblog"

    cut -f2-8 "$log_dir/jobs.txt" | parallel "${parallel_opts[@]}" run_job {1} {2} {3} {4} {5} {6} {7}
    local status=$?

    ## SECONDS counts from the start of the script
    local elapsed=$(printf "%dh %02dm %02ds" $(( $SECONDS/3600 )) $(( $SECONDS%3600/60 )) $(( $SECONDS%60 )))

    (( $status )) && {
        printf "\nFailed: %d (jobs: see the non-zero Exitval in %s)\n" $status "$joblog" >&2
        printf "Overall running time: %s\n" "$elapsed" >&2
        exit 1
    }

    printf "\nSuccess.\n"
    printf "Overall running time: %s\n" "$elapsed"
    exit 0
}

########################################################################
## collect-stats

## Collects the stats of the finished experiments of one variant directory into one table;
## the output goes to <out_file>, the counts '<collected> <not finished> <failed>' to <out_file>.status
function collect_one {
    local out_file="$1"
    local variant_dir="$2"
    local variant=$3
    local experiments=($4)

    ## The unsat cores of interpolants last: the table keeps the header of the first experiment,
    ## with its timeout per sample, which plot_fc_stats.py and plot_cnn_stats.py use for the benchmark
    local e others=() ucores=()
    for e in "${experiments[@]}"; do
        if [[ $e == ucore_* ]]; then ucores+=($e); else others+=($e); fi
    done
    experiments=("${others[@]}" "${ucores[@]}")

    local err_file=$(mktemp)
    local table= rows= notes=
    local n_ok=0 n_unfinished=0 n_failed=0
    local experiment out spec
    for experiment in "${experiments[@]}"; do
        ## The unsat cores of interpolants are not in EXPERIMENTS_SPEC (see UCORE_EXPERIMENTS in modes.sh)
        spec=$EXPERIMENTS_SPEC
        [[ $experiment == ucore_* ]] && spec=$UCORE_EXPERIMENTS_SPEC

        ## The time file is written at the end of the experiment, so it is empty while running
        grep -q '^real' "$variant_dir/$experiment.time.txt" 2>/dev/null || {
            notes+="Not finished: $variant/$experiment"$'\n'
            (( n_unfinished++ ))
            continue
        }

        ## collect_stats.sh resolves the paths relative to data/
        if out=$(cd "$DATA_DIR" && "$BASH" "$SCRIPTS_DIR/collect_stats.sh" \
                "$variant_dir/" "$spec" "^$variant/${experiment//./\\.}\$" 2>"$err_file"); then
            ## The first experiment keeps the header lines of the table, the others add only their row
            if [[ -z $table ]]; then
                table="$out"$'\n'
            else
                rows+=$(tail -n 1 <<<"$out")$'\n'
            fi
            [[ -s $err_file ]] && notes+=$(cat "$err_file")$'\n'
            (( n_ok++ ))
        else
            notes+="Failed: $variant/$experiment: $(tr '\n' ' ' <"$err_file")$out"$'\n'
            (( n_failed++ ))
        fi
    done
    rm -f "$err_file"

    printf "%s%s%s" "$table" "$rows" "$notes" >"$out_file"
    printf "%d %d %d\n" $n_ok $n_unfinished $n_failed >"$out_file.status"
}
export -f collect_one

## Runs collect_stats.sh for every finished experiment of the mode's jobs and writes one table
## per variant directory, and one file per benchmark with both widths
function action_collect_stats {
    local stats_dir=${STATS_DIR:-$PWD/stats/cav27}/$MODE

    ## One task per variant directory, in the order benchmark, width, depth, variant:
    ## <idx> <stats file> <header> <variant dir> <variant> <experiments>
    ## The CNN models are in <name>/<CNN_MODEL_SET>/<id> and their stats in <name>_cnn.txt
    local tasks=$(mktemp)
    local job_id model dataset experiment name model_id variant key
    local -A experiments stats_files headers
    local keys=()
    while IFS=$'\t' read -r job_id model dataset experiment; do
        [[ $job_id =~ $STATS_FILTER ]] || continue
        IFS=/ read -r name model_id variant _ <<<"$job_id"
        if [[ $model == *.onnx ]]; then
            key="$name/$CNN_MODEL_SET/$model_id/$(dataset_dir $name "$dataset")/$variant"
            stats_files[$key]="$stats_dir/${name}_cnn.txt"
        else
            key="$name/$model_id/$(dataset_dir $name "$dataset")/$variant"
            stats_files[$key]="$stats_dir/$name.txt"
        fi
        headers[$key]="$name $model_id $variant"
        [[ -n ${experiments[$key]} ]] || keys+=("$key")
        experiments[$key]+="$experiment "
    done < <(sort -s -t$'\t' -k10,10 "$JOBS_TMP" | cut -f2,4,5,7)

    local idx
    for idx in ${!keys[@]}; do
        key=${keys[$idx]}
        variant=${key##*/}
        printf "%d\t%s\t%s\t%s\t%s\t%s\n" $idx "${stats_files[$key]}" "${headers[$key]}" \
            "$DATA_DIR/explanations/$key" $variant "${experiments[$key]% }"
    done >"$tasks"

    local n_tasks=$(wc -l <"$tasks")
    printf "Stats filter: %s\nVariant directories: %d\nStats:  %s\n\n" "$STATS_FILTER" $n_tasks "$stats_dir"

    [[ $DRY_RUN == 1 ]] && {
        printf "DRY RUN - the first stats files and variant directories:\n"
        cut -f2,4 "$tasks" | sed "s|$stats_dir/||; s|$DATA_DIR/||" | head -20 | column -t -s$'\t'
        (( $n_tasks > 20 )) && printf "... (%d more)\n" $(( $n_tasks - 20 ))
        rm -f "$tasks"
        exit 0
    }

    mkdir -p "$stats_dir" || exit 1
    local tmp_dir=$(mktemp -d)

    ## The stats of different directories are independent, so collect them in parallel
    cut -f1,4-6 "$tasks" | parallel --jobs $SLOTS --colsep '\t' collect_one "$tmp_dir/{1}.txt" {2} {3} {4}

    ## Assemble the files in order, each table preceded by its header, e.g. "cifar 50x1 naive",
    ## each via a new file (see new_file_for)
    local n_ok=0 n_unfinished=0 n_failed=0
    local out_file header ok unfinished failed
    local -A new_files
    while IFS=$'\t' read -r idx out_file header _; do
        [[ -n ${new_files[$out_file]} ]] || new_files[$out_file]=$(new_file_for "$out_file") || exit 1

        {
            printf "%s\n" "$header"
            cat "$tmp_dir/$idx.txt"
            printf "\n"
        } >>"${new_files[$out_file]}"

        read -r ok unfinished failed <"$tmp_dir/$idx.txt.status"
        (( n_ok += ok, n_unfinished += unfinished, n_failed += failed ))
        (( $failed )) && printf "FAILED: %s (see %s)\n" "$header" "$out_file" >&2
    done <"$tasks"
    for out_file in "${!new_files[@]}"; do
        mv -f "${new_files[$out_file]}" "$out_file" || exit 1
    done

    rm -rf "$tmp_dir"

    printf "\nExperiments: %d collected, %d not finished, %d failed.\n" $n_ok $n_unfinished $n_failed
    printf "Stats files:\n"
    cut -f2 "$tasks" | uniq | sed 's/^/  /'
    rm -f "$tasks"

    (( $n_failed )) && exit 1
    exit 0
}

########################################################################
## plot-performance

## Plots the stats of collect-stats with plot_fc_stats.py and plot_cnn_stats.py
## Writes the CSVs of the run times of the other tool (run-verix-plus or run-cora) of the mode into <output dir>,
## for plot_compare_with_sota.py: fig-8_comparison-plots_<name>_<tool>.csv (50x models)
## and fig-8_comparison-plots_<name>200_<tool>.csv (200x), with the columns Algorithm,epsilon,layers,PAR2:
## the average PAR-2 of the samples per epsilon (e.g. 5%) and model depth (layers, from 1).
## The time of a sample is its time.txt of verix/verix1.py (cora/cora1.sh); a sample without it (a timeout or a
## failure), or with at least the timeout per explanation of the mode, counts as twice the timeout.
## The algorithm is the name of the tool (SOTA_TOOL_LABELS: VeriX+, CORA).
## Of a tool of SOTA_CNN_TOOLS, also of the CNN models: fig-9_CNN_performance-plots_<name>_cnn_<tool>.csv, with the
## columns Algorithm,epsilon,model,PAR2 (model: the id, e.g. NS1; for plot_cnn_stats.py).
## The models without the results of the tool are left out. Prints the written CSVs (only them with -n).
## USAGE: write_tool_csvs <output dir> <tool: verix or cora>
function write_tool_csvs {
    local output_dir="$1"
    local tool=$2
    local algorithm=${SOTA_TOOL_LABELS[$tool]}
    local width i name timeout_secs dataset n_samples depth vidx experiment results_dir csv rows par2
    local fidx family model_id
    for width in ${WIDTHS[@]}; do
        set_mode_for_width $width || continue

        for i in ${!NAMES[@]}; do
            name=${NAMES[$i]}
            mode_includes_benchmark $name || continue
            [[ " ${SOTA_NAMES[*]} " == *" $name "* ]] || continue

            timeout_secs=$(to_secs $(mode_timeout_per $i))
            dataset=$(mode_dataset $name)
            [[ -r $dataset ]] || continue
            ## The first line is the header
            n_samples=$(( $(awk 'END { print NR }' "$dataset") - 1 ))

            rows=()
            for vidx in ${!SOTA_EXPERIMENTS[@]}; do
                experiment=${SOTA_EXPERIMENTS[$vidx]}
                for depth in $(model_depths $name); do
                    is_excluded $name $width $depth $tool && continue

                    results_dir="$DATA_DIR/explanations/$name/${width}x$depth/$(dataset_dir $name "$dataset")/$tool/$experiment"
                    [[ -d $results_dir ]] || continue

                    par2=$(tool_par2 "$results_dir" $n_samples $timeout_secs)
                    ## e.g. eps5 -> 5%
                    rows+=("$algorithm,${experiment#eps}%,$depth,$par2")
                done
            done
            (( ${#rows[@]} )) || continue

            ## The prefix as output_prefix of plot_compare_with_sota.py
            write_tool_csv "$output_dir/fig-8_comparison-plots_${name}$( (( $width == 50 )) || printf %s $width )_$tool.csv" \
                "Algorithm,epsilon,layers,PAR2" "${rows[@]}"
        done
    done

    [[ " ${SOTA_CNN_TOOLS[*]} " == *" $tool "* ]] || return 0
    set_cnn_mode
    for name in ${CNN_NAMES[@]}; do
        mode_includes_benchmark $name || continue
        [[ " ${SOTA_NAMES[*]} " == *" $name "* ]] || continue

        for i in ${!NAMES[@]}; do
            [[ ${NAMES[$i]} == $name ]] && break
        done
        timeout_secs=$(to_secs $(mode_timeout_per $i))
        dataset=$(mode_dataset $name)
        [[ -r $dataset ]] || continue
        n_samples=$(( $(awk 'END { print NR }' "$dataset") - 1 ))

        rows=()
        for experiment in ${SOTA_EXPERIMENTS[@]}; do
            for fidx in ${!CNN_FAMILIES[@]}; do
                family=${CNN_FAMILIES[$fidx]}
                for depth in ${CNN_DEPTHS[@]}; do
                    is_cnn_excluded $name $family $depth $tool && continue
                    model_id=$family$depth

                    results_dir="$DATA_DIR/explanations/$name/$CNN_MODEL_SET/$model_id/$(dataset_dir $name "$dataset")/$tool/$experiment"
                    [[ -d $results_dir ]] || continue

                    par2=$(tool_par2 "$results_dir" $n_samples $timeout_secs)
                    rows+=("$algorithm,${experiment#eps}%,$model_id,$par2")
                done
            done
        done
        (( ${#rows[@]} )) || continue

        ## The prefix as output_prefix of plot_cnn_stats.py
        write_tool_csv "$output_dir/fig-9_CNN_performance-plots_${name}_cnn_$tool.csv" "Algorithm,epsilon,model,PAR2" "${rows[@]}"
    done
}

## The average PAR-2 of the samples of the results of a tool (see write_tool_csvs)
## USAGE: tool_par2 <results dir> <n_samples> <timeout per explanation [s]>
function tool_par2 {
    local results_dir="$1"
    local s
    for (( s=0; s < $2; ++s )); do
        if [[ -r $results_dir/$s/time.txt ]]; then cat "$results_dir/$s/time.txt"; else echo -; fi
    done | awk -v t=$3 '{ sum += ($1 == "-" || $1 >= t) ? 2*t : $1 } END { printf "%.2f", sum/NR }'
}

## Writes a CSV of write_tool_csvs (prints its name; only that with -n)
## USAGE: write_tool_csv <csv> <header> <row>...
function write_tool_csv {
    local csv="$1"
    local header="$2"
    shift 2
    printf "%s\n" "$csv"
    [[ $DRY_RUN == 1 ]] && return 0

    mkdir -p "$(dirname "$csv")" || exit 1
    ## Via a new file (see new_file_for)
    local tmp
    tmp=$(new_file_for "$csv") || exit 1
    {
        printf "%s\n" "$header"
        printf "%s\n" "$@"
    } >"$tmp" || { rm -f "$tmp"; exit 1; }
    mv -f "$tmp" "$csv" || exit 1
}

function action_plot_performance {
    local stats_dir=${STATS_DIR:-$PWD/stats/cav27}/$MODE
    local python=${PYTHON:-$(dirname "$DATA_DIR")/venv/bin/python}
    local output_dir=$DATA_DIR/output/cav27/$MODE
    local plot_scripts=(plot_fc_stats.py plot_cnn_stats.py)

    printf "Stats:  %s\nPlots:  %s\n\n" "$stats_dir" "$output_dir"

    local stats_files=("$stats_dir"/*.txt)
    [[ -e ${stats_files[0]} ]] || {
        printf "No stats files in %s; run first: %s collect-stats %s\n" "$stats_dir" "$0" $MODE >&2
        exit 1
    }

    "$python" -c 'import matplotlib, pandas' 2>/dev/null || {
        printf "%s lacks matplotlib or pandas; create the venv (python3 -m venv venv && venv/bin/pip install -r requirements.txt)\nin the repository or set PYTHON to a Python that has them.\n" "$python" >&2
        exit 1
    }

    ## The comparison of our results with the other tools, plot_compare_with_sota.py, also without their results
    ## in the mode (then without them, or ours only): it reads our stats like plot_fc_stats.py (also their timeouts),
    ## and the CSVs of the tools of write_tool_csvs from the output directory.
    ## It writes output_dir/fig-8_comparison-plots_PAR-2_ours_vs_sota_<layout>_<width>.pdf.
    local tool tool_csvs
    for tool in ${SOTA_TOOLS[@]}; do
        tool_csvs=$(write_tool_csvs "$output_dir" $tool) || exit 1
        if [[ -n $tool_csvs ]]; then
            printf "%s run times%s:\n%s\n\n" ${SOTA_TOOL_LABELS[$tool]} "$( [[ $DRY_RUN == 1 ]] && printf " (would write)" )" "$(sed 's/^/  /' <<<"$tool_csvs")"
        else
            printf "No results of %s of the mode: the comparison shows no %s.\n\n" $(tool_action $tool) ${SOTA_TOOL_LABELS[$tool]}
        fi
    done
    plot_scripts+=(plot_compare_with_sota.py)

    local script
    [[ $DRY_RUN == 1 ]] && {
        printf "DRY RUN - would run:\n"
        for script in "${plot_scripts[@]}"; do
            printf "  %s\n" "$python $CAV_DIR/lib/$script $stats_dir $output_dir"
        done
        exit 0
    }

    for script in "${plot_scripts[@]}"; do
        "$python" "$CAV_DIR/lib/$script" "$stats_dir" "$output_dir" || {
            printf "\nPlotting failed: %s\n" $script >&2
            exit 1
        }
    done

    printf "\nPlots:\n"
    ls -1 "$output_dir"/fig-{5,8,9}[-_]*.pdf 2>/dev/null | sed 's/^/  /'
    exit 0
}

########################################################################
## interpret

INTERPRET_SCRIPTS=(interpret_norm.sh interpret_diam.sh interpret_variants.sh interpret_ucore.sh)

## Runs the interpretation scripts on the mode's explanations; returns 1 if any failed
function run_interpretation {
    local script
    local failed=0

    printf "\nInterpretation: %s\n" "$DATA_DIR/output/cav27/$MODE"
    for script in "${INTERPRET_SCRIPTS[@]}"; do
        printf "\nRunning: %s %s\n" "$script" $MODE
        "$BASH" "$CAV_DIR/lib/$script" $MODE || {
            printf "%s failed!\n" "$script" >&2
            failed=1
        }
    done

    return $failed
}

function action_interpret {
    [[ $DRY_RUN == 1 ]] && {
        printf "DRY RUN - would run:\n"
        printf "  %s $MODE\n" "${INTERPRET_SCRIPTS[@]/#/$CAV_DIR/lib/}"
        exit 0
    }

    run_interpretation || exit 1
    exit 0
}

########################################################################
## relaxed-features

## Ours, as in Fig. 8 (plot_compare_with_sota.py); the other tools are SOTA_TOOLS
RELAXED_OURS_VARIANTS=(naive guide-all fix-all hybrid)
RELAXED_OURS_EXPERIMENT=itp_aweak_bstrong

## Prints the explanations of the mode to analyze, one per line:
## <name> <width> <depth> <tool label> <configuration> <phi file> <dataset> <model> <cache file> <outer: 0/1>,
## of the CNN models with the width cnn and the model id as the depth (e.g. NS1)
function relaxed_tasks {
    local relaxed_dir=${STATS_DIR:-$PWD/stats/cav27}/$MODE/relaxed
    local outer_filter=$OUTER_FILTER
    local max_depth=${RELAXED_MAX_DEPTH:-$(mode_relaxed_max_depth)}
    local max_cnn_depth=${RELAXED_MAX_CNN_DEPTH:-$(mode_relaxed_max_cnn_depth)}
    local width i name dataset depth model_id model dir tool experiment variant phi outer
    for width in ${WIDTHS[@]}; do
        set_mode_for_width $width || continue

        for i in ${!NAMES[@]}; do
            name=${NAMES[$i]}
            mode_includes_benchmark $name || continue
            dataset=$(mode_dataset $name)
            [[ -r $dataset ]] || continue

            for depth in $(model_depths $name); do
                (( $depth <= $max_depth )) || continue
                model_id=${width}x$depth
                model="$DATA_DIR/models/$name/${name}_$model_id.nnet"
                dir="$name/$model_id/$(dataset_dir $name "$dataset")"

                for tool in ${SOTA_TOOLS[@]}; do
                    for experiment in ${SOTA_EXPERIMENTS[@]}; do
                        [[ -n $FILTER && ! $name/$model_id/$tool/$experiment =~ $FILTER ]] && continue
                        phi="$DATA_DIR/explanations/$dir/$tool/$experiment.phi.txt"
                        [[ -s $phi ]] || continue
                        ## e.g. eps5 -> 5%; the interval explanations always get the outer widths
                        printf "%s\t%d\t%d\t%s\t%s\t%s\t%s\t%s\t%s\t%d\n" $name $width $depth \
                            ${SOTA_TOOL_LABELS[$tool]} ${experiment#eps}% "$phi" "$dataset" "$model" \
                            "$relaxed_dir/$dir/$tool/$experiment.txt" 0
                    done
                done

                outer=0
                [[ -n $outer_filter && $name/$model_id/ =~ $outer_filter ]] && outer=1
                experiment=$RELAXED_OURS_EXPERIMENT
                for variant in ${RELAXED_OURS_VARIANTS[@]}; do
                    [[ -n $FILTER && ! $name/$model_id/$variant/$experiment =~ $FILTER ]] && continue
                    phi="$DATA_DIR/explanations/$dir/$variant/$experiment.phi.txt"
                    [[ -s $phi ]] || continue
                    printf "%s\t%d\t%d\t%s\t%s\t%s\t%s\t%s\t%s\t%d\n" $name $width $depth Ours $variant "$phi" "$dataset" \
                        "$model" "$relaxed_dir/$dir/$variant/$experiment$( (( $outer )) && printf .outer ).txt" $outer
                done
            done
        done
    done

    local family
    for name in ${CNN_NAMES[@]}; do
        mode_includes_benchmark $name || continue
        dataset=$(mode_dataset $name)
        [[ -r $dataset ]] || continue

        for family in ${CNN_FAMILIES[@]}; do
            for depth in ${CNN_DEPTHS[@]}; do
                (( $depth <= $max_cnn_depth )) || continue
                model_id=$family$depth
                model="$DATA_DIR/models/$name/$CNN_MODEL_SET/$model_id.onnx"
                dir="$name/$CNN_MODEL_SET/$model_id/$(dataset_dir $name "$dataset")"

                ## The tools that also run on the CNN models, as in make_cnn_jobs
                for tool in ${SOTA_CNN_TOOLS[@]}; do
                    is_cnn_excluded $name $family $depth $tool && continue
                    for experiment in ${SOTA_EXPERIMENTS[@]}; do
                        [[ -n $FILTER && ! $name/$model_id/$tool/$experiment =~ $FILTER ]] && continue
                        phi="$DATA_DIR/explanations/$dir/$tool/$experiment.phi.txt"
                        [[ -s $phi ]] || continue
                        printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%d\n" $name cnn $model_id \
                            ${SOTA_TOOL_LABELS[$tool]} ${experiment#eps}% "$phi" "$dataset" "$model" \
                            "$relaxed_dir/$dir/$tool/$experiment.txt" 0
                    done
                done

                outer=0
                [[ -n $outer_filter && $name/$CNN_MODEL_SET/$model_id/ =~ $outer_filter ]] && outer=1
                experiment=$RELAXED_OURS_EXPERIMENT
                for variant in ${RELAXED_OURS_VARIANTS[@]}; do
                    is_cnn_excluded $name $family $depth $variant && continue
                    is_relaxed_cnn_excluded $name $family $depth $variant && continue
                    [[ -n $FILTER && ! $name/$model_id/$variant/$experiment =~ $FILTER ]] && continue
                    phi="$DATA_DIR/explanations/$dir/$variant/$experiment.phi.txt"
                    [[ -s $phi ]] || continue
                    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%d\n" $name cnn $model_id Ours $variant "$phi" \
                        "$dataset" "$model" \
                        "$relaxed_dir/$dir/$variant/$experiment$( (( $outer )) && printf .outer ).txt" $outer
                done
            done
        done
    done
}

## Whether the cache file of relaxed_features.py is newer than the explanations and the script, with a line per
## explanation (one lost in assembling it is redone)
function relaxed_cached {
    local phi="$1"
    local cache="$2"

    [[ -s $cache && $cache -nt $phi && $cache -nt $SCRIPTS_DIR/cav27/lib/relaxed_features.py ]] &&
        (( $(wc -l <"$cache") == $(grep -c . "$phi") ))
}
export -f relaxed_cached

## One explanation of an explanation file (so that the explanations of a file are analyzed in parallel too):
## relaxed_features.py --index <k> into the part file <cache>.parts/<k>.txt, unless it is up to date
## (the parts of an interrupted run are kept); the last part of the file makes its cache file (relaxed_assemble)
function relaxed_one {
    local phi="$1"
    local dataset="$2"
    ## $3: the model, not needed (the explanations define their neuron variables)
    local cache="$4"
    local outer=$5
    local index=$6
    local n=$7

    local parts="$cache.parts"
    local part="$parts/$index.txt"
    [[ -s $part && $part -nt $phi && $part -nt $SCRIPTS_DIR/cav27/lib/relaxed_features.py ]] || {
        local opts=()
        (( $outer )) && opts+=(--outer)
        mkdir -p "$parts" || return 1
        ## Via a new file (see new_file_for)
        local tmp
        tmp=$(new_file_for "$part") || return 1
        "$PYTHON" "$SCRIPTS_DIR/cav27/lib/relaxed_features.py" "$phi" "$dataset" "${opts[@]}" --index $index >"$tmp" || {
            rm -f "$tmp"
            printf "relaxed_features.py failed: %s (explanation %d)\n" "$phi" $index >&2
            return 1
        }
        mv -f "$tmp" "$part"
    }

    ## The file is done once all its parts are (more jobs finishing at once may each make the same cache file)
    relaxed_assemble "$phi" "$cache" $n || return 0
    printf "Done: %s\n" "${phi#$DATA_DIR/explanations/}"
}
export -f relaxed_one

## <phi> <cache> <explanations> -> the cache file of the parts of relaxed_one, if all of them are there (in the order
## of the explanations; the parts are kept, see action_relaxed_features); returns 1 otherwise
function relaxed_assemble {
    local phi="$1"
    local cache="$2"
    local n=$3

    local parts="$cache.parts"
    local k
    for (( k = 1; k <= $n; k++ )); do
        [[ -s $parts/$k.txt ]] || return 1
    done
    ## Via a new file (see new_file_for)
    local tmp
    tmp=$(new_file_for "$cache") || return 1
    ## Checked by the lines: the status of the loop is only of its last cat (one failed in long, 2026-12-31)
    for (( k = 1; k <= $n; k++ )); do
        cat "$parts/$k.txt"
    done >>"$tmp" && (( $(wc -l <"$tmp") == $n )) || {
        rm -f "$tmp"
        return 1
    }
    mv -f "$tmp" "$cache"
}
export -f relaxed_assemble

function action_relaxed_features {
    local output_dir=$DATA_DIR/output/cav27/$MODE

    "$PYTHON" -c 'import numpy, scipy' 2>/dev/null || {
        printf "%s lacks numpy or scipy (as for spexplain interpret); set PYTHON to a Python that has them.\n" "$PYTHON" >&2
        exit 1
    }

    local tasks=$(mktemp)
    relaxed_tasks >"$tasks"
    local n_tasks=$(wc -l <"$tasks")
    (( $n_tasks )) || {
        printf "No explanations of run-verix-plus, run-cora or of ours (as in Fig. 8 and of the CNN models) in the mode.\n" >&2
        rm -f "$tasks"
        exit 1
    }
    ## The explanations of the files to analyze, as jobs: <phi> <dataset> <model> <cache> <outer> <index> <explanations>,
    ## those of the smallest files first (mostly the fastest ones: a run stopped early has the most files done, for
    ## --tables-only)
    local todo=$(mktemp)
    local phi dataset model cache outer n k size
    while IFS=$'\t' read -r _ _ _ _ _ phi dataset model cache outer; do
        relaxed_cached "$phi" "$cache" && {
            ## Left from a run stopped after the cache file was made
            rm -rf "$cache.parts"
            continue
        }
        n=$(grep -c . "$phi")
        size=$(stat -c %s "$phi")
        for (( k = 1; k <= $n; k++ )); do
            printf "%s\t%s\t%s\t%s\t%s\t%s\t%d\t%d\n" $size "$phi" "$dataset" "$model" "$cache" $outer $k $n
        done
    done <"$tasks" | sort -s -t$'\t' -k1,1n | cut -f2- >"$todo"
    local n_todo=$(cut -f1 "$todo" | sort -u | wc -l)

    printf "Explanation files: %d (%d to analyze, %d explanations; %d with the outer widths)\nParallel:    %d jobs at once\nTables:      %s\n\n" \
        $n_tasks $n_todo $(wc -l <"$todo") $(awk -F'\t' '$10' "$tasks" | wc -l) $SLOTS "$output_dir/table-relaxed_*"
    check_cpus

    [[ $DRY_RUN == 1 ]] && {
        printf "DRY RUN - the explanation files:\n"
        cut -f4,5,6,10 "$tasks" | sed "s|$DATA_DIR/explanations/||" | column -t -s$'\t'
        rm -f "$tasks" "$todo"
        exit 0
    }

    mkdir -p "$output_dir" || exit 1

    ## The tables are written also if some explanation files failed, without them
    local failed=0
    [[ $TABLES_ONLY == 1 ]] || {
        ## One thread of the linear algebra per job (by default as many as the CPUs, in each job); the analysis of
        ## a large explanation takes GBs (dense matrices), hence the memory bound
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        parallel --jobs $SLOTS --memfree ${RELAXED_MEMFREE:-16G} --colsep '\t' --halt never \
            relaxed_one {1} {2} {3} {4} {5} {6} {7} <"$todo" || failed=1
    }
    ## The cache files of the explanation files with all their parts (also of a stopped run, for --tables-only),
    ## then without the parts
    local n_left=0
    while IFS=$'\t' read -r phi _ _ cache _ _ n; do
        relaxed_cached "$phi" "$cache" || relaxed_assemble "$phi" "$cache" $n || {
            (( ++n_left ))
            [[ $TABLES_ONLY == 1 ]] || {
                printf "Not all the explanations analyzed: %s\n" "${phi#$DATA_DIR/explanations/}" >&2
                failed=1
            }
            continue
        }
        rm -rf "$cache.parts"
    done < <(awk -F'\t' '!seen[$1]++' "$todo")
    rm -f "$todo"
    [[ $TABLES_ONLY == 1 ]] && (( $n_left )) &&
        printf "Tables only: left out the explanation files not analyzed: %d\n\n" $n_left

    ## One CSV per benchmark and width (and of the CNN models): the means over the convex explanations, and the counts of the explanations
    ## without the timeouts (the non-convex ones are only counted, see relaxed_features.py)
    local name width csv tmp
    while IFS=$'\t' read -r name width; do
        case $width in
        50)  csv="$output_dir/table-relaxed_$name.csv" ;;
        cnn) csv="$output_dir/table-relaxed_${name}_cnn.csv" ;;
        *)   csv="$output_dir/table-relaxed_$name$width.csv" ;;
        esac
        ## Via a new file (see new_file_for)
        tmp=$(new_file_for "$csv") || exit 1
        {
            printf "Model Size,Tool,Configuration,Convex,Non-convex,Relaxed [%%],Linf diameter [%%],Inner [%%],Outer [%%]\n"
            awk -F'\t' -v name=$name -v width=$width '$1 == name && $2 == width' "$tasks" |
            while IFS=$'\t' read -r _ _ depth tool config phi _ _ cache _; do
                ## Only the up-to-date results (not those left from older explanations or an older script)
                relaxed_cached "$phi" "$cache" || continue
                awk -v prefix="$depth,$tool,$config" '
                    $6 == "nonconvex" || $6 == "undefined" { nonconvex++; next }
                    $6 != "convex" { next }
                    { n++; relaxed += $1/$2; diameter += $3; inner += $4; if ($5 == "-") no_outer = 1; else outer += $5 }
                    END {
                        if (!n) { printf "%s,0,%d,-,-,-,-\n", prefix, nonconvex; exit }
                        printf "%s,%d,%d,%.1f,%.3g,%.1f,%s\n", prefix, n, nonconvex, 100*relaxed/n, 100*diameter/n,
                            100*inner/n, no_outer ? "-" : sprintf("%.1f", 100*outer/n)
                    }' "$cache"
            done
        } >"$tmp" || { rm -f "$tmp"; exit 1; }
        mv -f "$tmp" "$csv" || exit 1
        printf "%s\n" "$csv"
    done < <(cut -f1,2 "$tasks" | awk '!seen[$0]++')
    rm -f "$tasks"

    "$PYTHON" "$CAV_DIR/lib/table_relaxed.py" "$output_dir" || exit 1

    ## All the tables in one PDF, if pdflatex is available (as in the image docker/tacas27)
    if command -v pdflatex >/dev/null; then
        ( cd "$output_dir" && pdflatex -interaction=nonstopmode -halt-on-error -jobname=table-relaxed \
            -output-directory="$output_dir" "\\def\\mode{$MODE}\\input{$CAV_DIR/lib/tables_relaxed.tex}" >/dev/null ) &&
            rm -f "$output_dir"/table-relaxed.{aux,log} &&
            printf "%s\n" "$output_dir/table-relaxed.pdf" ||
            printf "pdflatex failed, see %s\n" "$output_dir/table-relaxed.log" >&2
    else
        printf "No pdflatex: the tables are not compiled into %s\n" "$output_dir/table-relaxed.pdf" >&2
    fi
    (( $failed )) && {
        printf "\nSome explanation files failed, see above; the tables are without them.\n" >&2
        exit 1
    }
    exit 0
}

########################################################################
## run-verix-plus

## Returns 1 unless VeriX-plus can run: installed, with Marabou built without Gurobi (see verix/verix1.py)
function check_verix {
    local verix_dir=${VERIX_DIR:-$HOME/VeriX-plus}
    local python=${VERIX_PYTHON:-$verix_dir/venv/bin/python}

    [[ -r $verix_dir/VeriX.py && -x $python ]] || {
        printf "VeriX-plus not found in %s (with %s), see the image docker/cav27/verix.\n" "$verix_dir" "$python" >&2
        return 1
    }

    ## With Gurobi, Marabou would solve the queries by Gurobi, not only by its preprocessing
    local marabou_core=("$verix_dir"/Marabou/maraboupy/MarabouCore*.so)
    [[ -r ${marabou_core[0]} ]] || {
        printf "Marabou of VeriX-plus not found: %s\n" "${marabou_core[0]}" >&2
        return 1
    }
    ldd "${marabou_core[0]}" 2>/dev/null | grep -q libgurobi && {
        printf "Marabou of VeriX-plus is built with Gurobi (see verix/verix1.py): %s\n" "${marabou_core[0]}" >&2
        return 1
    }

    return 0
}

########################################################################
## run-cora

## Returns 1 unless CORA can run: the compiled application with the MATLAB Runtime (CORA_BIN),
## or MATLAB and CORA with cora_explain_dataset.m
## Sets (and exports, for the jobs) how CORA runs, see cora/backend
function check_cora {
    source "$CAV_DIR/cora/backend"
    set_cora_backend || return 1

    ## The outputs of the CNN models to check the networks of CORA against, by cora/onnx_reference.py; the compiled
    ## CORA takes their networks imported by cora/build.sh (see cora/cora1.sh)
    cut -f4 "$JOBS_TMP" | grep -q '\.onnx$' && {
        python3 -c 'import onnx, numpy' 2>/dev/null || {
            printf "The CNN models of CORA need the Python packages onnx and numpy (python3), e.g. python3-onnx.\n" >&2
            return 1
        }
        [[ -z $CORA_BIN || -r $(dirname "$CORA_BIN")/networks/sha256sums.txt ]] || {
            printf "The compiled CORA lacks the imported CNN models (networks/ next to %s): rebuild by cora/build.sh\n" \
                "$CORA_BIN" >&2
            return 1
        }
    }

    if [[ -n $CORA_BIN ]]; then
        printf "CORA:        %s\nRuntime:     %s\n\n" "$CORA_BIN" "$MCR_ROOT"
    else
        printf "CORA:        %s, by %s\n\n" "$CORA_DIR" "$MATLAB"
    fi
    return 0
}

########################################################################
## run-verix-plus, run-cora, run-sota

## <tool> -> the action that runs it alone
function tool_action {
    case $1 in
    verix) printf "run-verix-plus" ;;
    *)     printf "run-%s" $1 ;;
    esac
}

## The jobs of the tools of the action (ACTION_TOOLS) in one queue, with the job list and the joblog in the
## subdirectory of the log directory named after the tool (verix, cora), or sota for run-sota
function action_run_tools {
    printf "Parallel:    %d jobs at once\n\n" $SLOTS
    check_cpus

    print_estimate

    local tool
    for tool in ${ACTION_TOOLS[@]}; do
        check_$tool || {
            [[ $DRY_RUN == 1 ]] || exit 1
            printf "%s cannot run, see above.\n\n" ${SOTA_TOOL_LABELS[$tool]} >&2
        }
    done

    local log_name=sota
    (( ${#ACTION_TOOLS[@]} == 1 )) && log_name=${ACTION_TOOLS[0]}
    run_jobs "${LOG_DIR:-$DATA_DIR/logs/cav27/$MODE}/$log_name"
}

## The directories of the results of the mode for action_archive (the dataset ones of the explanations in the
## physical directory of data/explanations), one per line
function archive_sources {
    local d
    for d in "$DATA_DIR/output/cav27/$MODE" "$DATA_DIR/logs/cav27/$MODE" "${STATS_DIR:-$PWD/stats/cav27}/$MODE"; do
        [[ -d $d ]] && printf "%s\n" "$d"
    done
    local explanations
    explanations=$(cd "$DATA_DIR/explanations" 2>/dev/null && pwd -P) || return 0
    find "$explanations" -mindepth 3 -maxdepth 4 -type d -name "$(archive_dataset_dir)" -prune | sort
}

## The dataset directory of the explanations of the mode, e.g. s100_scaled_long (s100_scaled in full)
function archive_dataset_dir {
    dataset_dir ${NAMES[0]} "$(mode_dataset ${NAMES[0]})"
}

## The commit of the run of the mode: of the index of runme_distributed.sh, or of the logs (commit.txt, the
## newest), otherwise the current one (with a warning)
function archive_commit {
    local log_dir=$DATA_DIR/logs/cav27/$MODE
    local commit
    commit=$(sed -n '1s/.* COMMIT=\([^ ,]*\).*/\1/p' "$log_dir"/distributed-{run,run-verix-plus,run-cora,run-sota}.txt 2>/dev/null | head -n 1)
    [[ -z $commit ]] && {
        local f=$(find "$log_dir" -name commit.txt -printf "%T@ %p\n" 2>/dev/null | sort -n | tail -n 1 | cut -d' ' -f2-)
        [[ -n $f ]] && commit=$(head -n 1 "$f")
    }
    [[ -z $commit ]] && {
        commit=$(current_commit)
        printf "WARNING: no commit recorded in %s, the current one: %s\n" "$log_dir" $commit >&2
    }
    printf "%s" $commit
}

## The number of the next archive of the mode: one more than the largest of the previous ones
function archive_number {
    local dataset=$(archive_dataset_dir)
    local explanations
    explanations=$(cd "$DATA_DIR/explanations" 2>/dev/null && pwd -P)
    {
        ls "$DATA_DIR/output/cav27" "$DATA_DIR/logs/cav27" "${STATS_DIR:-$PWD/stats/cav27}" 2>/dev/null |
            sed -n "s/^${MODE}_\([0-9][0-9]*\)_.*/\1/p"
        [[ -n $explanations ]] &&
            find "$explanations" -mindepth 3 -maxdepth 4 -type d -name "${dataset}_cav27_[0-9]*_*" -prune -printf "%f\n" |
            sed -n "s/^${dataset}_cav27_\([0-9][0-9]*\)_.*/\1/p"
    } | sort -n | tail -n 1 | awk '{ n = $1 } END { print n + 1 }'
}

function action_archive {
    local sources=()
    mapfile -t sources < <(archive_sources)
    (( ${#sources[@]} )) || {
        printf "Nothing to archive of mode %s.\n" "$MODE" >&2
        exit 1
    }

    local archive="$(archive_number)_$(archive_commit)${ARCHIVE_SUFFIX:+_$ARCHIVE_SUFFIX}"
    local d new targets=() conflicts=0
    for d in "${sources[@]}"; do
        if [[ $(basename "$d") == $MODE ]]; then
            new="${d}_$archive"
        else
            new="${d}_cav27_$archive"
        fi
        targets+=("$new")
        [[ -e $new ]] && {
            printf "Already exists: %s\n" "$new" >&2
            (( ++conflicts ))
        }
    done
    (( $conflicts )) && exit 1

    printf "Archive:     %s (%d directories)%s\n\n" "$archive" ${#sources[@]} "$( [[ $DRY_RUN == 1 ]] && printf ", dry run")"
    local i failed=0
    for i in ${!sources[@]}; do
        printf "%s -> %s\n" "${sources[$i]}" "$(basename "${targets[$i]}")"
        [[ $DRY_RUN == 1 ]] && continue
        mv -n -- "${sources[$i]}" "${targets[$i]}" && [[ ! -e ${sources[$i]} ]] || {
            printf "Failed: %s\n" "${sources[$i]}" >&2
            (( ++failed ))
        }
    done
    (( $failed )) && exit 1
    exit 0
}

########################################################################

## The files of the jobs of a previous run: those of run1.sh, or the results directory and the explanations of
## verix/verix1.sh (cora/cora1.sh, also its log)
[[ $REMOVE_OUTPUTS == 1 ]] && {
    n_removed=0
    while IFS=$'\t' read -r _ _ _ model dataset variant experiment _; do
        (( ++n_removed ))
        [[ $DRY_RUN == 1 ]] && continue
        dir=$(explanations_dir "$model" "$dataset" $variant)
        if [[ $variant == verix ]]; then
            rm -rf -- "$dir/$experiment" "$dir/$experiment.phi.txt"
        elif [[ $variant == cora ]]; then
            rm -rf -- "$dir/$experiment" "$dir/$experiment".{log,phi.txt}
        else
            rm -f -- "$dir/$experiment".{out,err,phi,stats,times,time}.txt
        fi || exit 1
    done <"$JOBS_TMP"
    printf "%s the files of the previous run of %d jobs\n" "$( [[ $DRY_RUN == 1 ]] && echo Would remove || echo Removed)" $n_removed
    exit 0
}

case $ACTION in
run)
    action_run
    ;;
collect-stats)
    action_collect_stats
    ;;
plot-performance)
    action_plot_performance
    ;;
interpret)
    action_interpret
    ;;
run-verix-plus|run-cora|run-sota)
    action_run_tools
    ;;
relaxed-features)
    action_relaxed_features
    ;;
archive)
    action_archive
    ;;
esac
