#!/usr/bin/env bash
## The distributed run of runme.sh on a cluster: the jobs of the action and the mode as batches of whole models,
## each batch one submission through WRAPPER (one node), all running at the same time.
## The models are packed into the fewest batches that fit them, each up to BATCH_TIME_TARGET of NODE_TIME_LIMIT
## (more only with a model whose worst case alone is over it) and NODE_MEM_GB of memory; each batch gets
## the time limit of its worst case (every explanation times out), at most NODE_TIME_LIMIT.
## The models are spread evenly: the largest first (by the larger of their shares of the time and the memory
## of a node), each into the batch where the sum of its time and memory shares stays the lowest.
## The memory of a batch is the sum of the estimated peaks of its jobs that can run at the same time (the largest
## ones, as many as slots), estimated from the architectures of their networks, their variants and experiments,
## and their timeouts per sample by lib/memory_estimates.py (with PYTHON; it reads the CNN models from their
## manifests).
##
## USAGE: WRAPPER=<script> ./runme_distributed.sh <action> <mode> [--resume | --resume-failed | --archive[=<suffix>] |
##            --overwrite] [-n] [-h]
##
## Actions: run, run-verix-plus, run-cora, run-sota (see runme.sh)
##
## A batch is runme.sh with FILTER='^(<name>/<model id>|...)/', e.g. '^(gtsrb/50x1|mnist/NAB1)/', so it has its own
## log directory (see LOG_DIR in runme.sh), and the time limit TIME (HH:MM:SS) for the wrapper (e.g. sbatch -t).
## Its worst case is the longest job if it has at most as many jobs as slots, otherwise the total of the jobs over
## the slots plus the longest job (it holds whatever the actual run times), plus TIME_MARGIN.
## The jobs whose worst case alone exceeds NODE_TIME_LIMIT (e.g. the ucore jobs of full) are listed by id,
## and their batches capped to it: they may be killed with the batch, and --resume restarts them from scratch;
## also those that exceed it only with TIME_MARGIN are reported.
## The batches go to the index data/logs/cav27/<mode>/distributed-<action>.txt (also printed).
##
## Options:
##   --resume  resubmit only the batches of the index with remaining jobs, each with --resume
##             (with NPROC and CPU_PERCENTAGE of the index)
##   --resume-failed
##             as --resume, but the batches with failed or remaining jobs, each with --resume-failed
##             (the failed jobs are rerun from scratch)
##   --archive[=<suffix>]
##             a fresh run after a previous one of the action (its index exists): first archive the results of
##             the mode (runme.sh archive, with the suffix: all its actions, e.g. also of run-verix-plus)
##   --overwrite
##             a fresh run after a previous one of the action, over its results: the files of the run's jobs are
##             removed before the submission (runme.sh --only-remove-outputs), those of other jobs and actions stay
##             (without --archive or --overwrite, a fresh run after a previous one of the action is refused)
##   -n        dry run - only print the batches and their time limits (and what --archive would rename);
##             with --resume(-failed), the finished, failed and remaining jobs of each batch
##   -h        display this help and exit
##
## Env. variables:
##   WRAPPER           (required) the script that submits a batch, e.g. ~/slurm/sbatch.sh,
##                     with TIME as its time limit; on a single machine, use runme.sh instead
##   NPROC             the hardware threads of a node, as nproc prints there (default: 256)
##   CPU_PERCENTAGE    percentage of NPROC to use (default: 50)
##   NODE_TIME_LIMIT   the maximum time limit of a batch, e.g. 24h or 30m (default: 24h)
##   TIME_MARGIN       percentage added to the worst case of a batch (default: 25)
##   BATCH_TIME_TARGET percentage of NODE_TIME_LIMIT that a batch takes, more only for a model whose worst case
##                     alone is over it; lower makes more, shorter batches running at the same time (default: 25)
##   NODE_MEM_GB       the memory of a node that a batch takes, in GB, more only for a model whose estimate
##                     alone is over it; 0 for no memory bound (default: 220, of a node of 236 GiB)
##   PYTHON            Python for the memory estimates (default: python3)
##   FILTER            regex over the job ids: only the models with a matching job (all their jobs run)
## The others, e.g. ENV or DEBUG of the wrapper, pass through to the batches; LOG_DIR is not allowed.

SCRIPT=$(realpath "$0")
CAV_DIR=$(dirname "$SCRIPT")
DATA_DIR=$(dirname "$(dirname "$CAV_DIR")")
RUNME="$CAV_DIR/runme.sh"

source "$CAV_DIR/lib/commit.sh"
## MEMOUT_PER of the tools, for the memory estimates
source "$CAV_DIR/lib/modes.sh"

function usage {
    ## The header comment, up to the first line that is not a '##' comment
    awk 'NR > 1 && !/^##/ { exit } /^##/ { sub(/^## ?/, ""); print }' "$SCRIPT"

    [[ -n $1 ]] && exit $1
}

DISTRIBUTED_ACTIONS=(run run-verix-plus run-cora run-sota)

ACTION=
MODE=
RESUME=0
ARCHIVE=0
OVERWRITE=0
for arg; do
    case $arg in
    --resume)
        RESUME=1
        ;;
    --resume-failed)
        RESUME=2
        ;;
    --archive)
        ARCHIVE=1
        ;;
    --archive=*)
        ARCHIVE=1
        ARCHIVE_SUFFIX=${arg#--archive=}
        ;;
    --overwrite)
        OVERWRITE=1
        ;;
    -n)
        DRY_RUN=1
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

(( $ARCHIVE && ($RESUME || $OVERWRITE) )) && {
    printf "Option --archive is for a fresh run, without --resume(-failed) and --overwrite.\n" >&2
    exit 1
}
(( $OVERWRITE && $RESUME )) && printf "WARNING: --overwrite has no effect with --resume(-failed)\n" >&2

[[ " ${DISTRIBUTED_ACTIONS[*]} " == *" $ACTION "* ]] || {
    printf "Unrecognized action: %s (expected one of: %s)\n\n" "$ACTION" "${DISTRIBUTED_ACTIONS[*]}" >&2
    usage 1 >&2
}

[[ -n $WRAPPER ]] || {
    printf "WRAPPER is not set: the batches are to be submitted on a cluster; on a single machine, use runme.sh\n" >&2
    exit 1
}

[[ -z $LOG_DIR ]] || {
    printf "LOG_DIR is not allowed: each batch has its own log directory, by its FILTER\n" >&2
    exit 1
}

NPROC=${NPROC:-256}
export CPU_PERCENTAGE=${CPU_PERCENTAGE:-50}
NODE_TIME_LIMIT=${NODE_TIME_LIMIT:-24h}
TIME_MARGIN=${TIME_MARGIN:-25}
BATCH_TIME_TARGET=${BATCH_TIME_TARGET:-25}
## The memory estimates are of the explanations of spexplain and of the other tools (see lib/memory_estimates.py)
NODE_MEM_GB=${NODE_MEM_GB:-220}
PYTHON=${PYTHON:-python3}
## The batches compute the same slots (see runme.sh)
export CPUS=$NPROC
SLOTS=$(( ($NPROC*$CPU_PERCENTAGE + 50)/100 ))
(( $SLOTS >= 1 )) || SLOTS=1

function to_secs {
    local t=$1
    case $t in
    *h) printf "%d" $(( ${t%h}*3600 )) ;;
    *m) printf "%d" $(( ${t%m}*60 )) ;;
    *s) printf "%d" ${t%s} ;;
    *)  printf "%d" $t ;;
    esac
}

LIMIT_SECS=$(to_secs $NODE_TIME_LIMIT)
TARGET_SECS=$(( $LIMIT_SECS*$BATCH_TIME_TARGET/100 ))

INDEX="$DATA_DIR/logs/cav27/$MODE/distributed-$ACTION.txt"

## <index> -> the batches, without the comments: <batch> <time> <jobs/slots> <worst case> [<memory>] <filter>
## (the memory since the memory bound)
function read_batches {
    grep -v '^#' "$1"
}

## Packs the models of the jobs into the batches; stdin: <worst secs> <job id> ... of all jobs, the selected models
## in MODELS (one per line), the estimated memory of the jobs in ESTIMATES (<job id> <GB> per line, none without
## the memory bound); stdout: the index
function pack {
    awk -F'\t' -v slots=$SLOTS -v limit=$LIMIT_SECS -v target=$TARGET_SECS -v margin=$TIME_MARGIN -v node_mem=$NODE_MEM_GB \
        -v models_file=<(printf "%s\n" "$MODELS") -v estimates_file=<(printf "%s\n" "$ESTIMATES") '
    function bound(n, sum, max) { return (n <= slots ? max : sum/slots + max) * (1 + margin/100) }
    ## The memory of batch b with model m (if not ""): the sum of the slots largest estimates of its jobs
    function mem(b, m,   ms, n_ms, e, n_e, i, j, sum) {
        n_ms = split(bmodels[b], ms, "|")
        if (m != "") ms[++n_ms] = m
        n_e = 0
        for (i = 1; i <= n_ms; i++)
            for (j = 1; j <= n[ms[i]]; j++) e[++n_e] = est[ms[i], j]
        n_e = asort(e)
        sum = 0
        for (i = n_e; i >= 1 && i > n_e - slots; i--) sum += e[i]
        return sum
    }
    ## Rounded up to 15 minutes, at most the limit
    function time_limit(b) {
        b = int((b + 899)/900)*900
        if (b > limit) b = limit
        return sprintf("%02d:%02d:%02d", int(b/3600), int(b%3600/60), b%60)
    }
    function hours(s) { return sprintf("%.1fh", s/3600) }
    function time_secs(t,   a) { split(t, a, ":"); return a[1]*3600 + a[2]*60 + a[3] }
    BEGIN {
        while ((getline m <models_file) > 0) if (m != "") selected[m] = 1
        while ((getline l <estimates_file) > 0) if (split(l, a, "\t") == 2) job_est[a[1]] = a[2]
    }
    {
        split($2, id, "/")
        m = id[1] "/" id[2]
        if (!(m in selected)) next
        if (!(m in n)) models[++n_models] = m
        n[m]++
        est[m, n[m]] = (node_mem ? job_est[$2] : 0)
        sum[m] += $1
        if ($1 > max[m]) max[m] = $1

        if ($1 > limit) over_jobs = over_jobs " " $2 " (" hours($1) ")"
        else if ($1*(1 + margin/100) > limit) {
            n_margin_jobs++
            if ($1 > margin_max) margin_max = $1
            if (!(m in margin_models)) { margin_models[m] = 1; margin_list = margin_list " " m }
        }
    }
    END {
        ## The caps of a model: its own worst case and memory, if over the target and the memory of a node
        for (i = 1; i <= n_models; i++) {
            m = models[i]
            own_time[m] = bound(n[m], sum[m], max[m])
            own_mem[m] = (node_mem ? mem(0, m) : 0)
            if (node_mem && own_mem[m] > node_mem) over_mem_models = over_mem_models sprintf(" %s (%.0fG)", m, own_mem[m])
            ## Its share of a node, the larger of the time and the memory ones
            share[m] = own_time[m]/target
            if (node_mem && own_mem[m]/node_mem > share[m]) share[m] = own_mem[m]/node_mem
        }
        ## Decreasing by the share, then by the total (insertion sort, a few hundred models)
        for (i = 2; i <= n_models; i++) {
            m = models[i]
            for (j = i - 1; j >= 1 && (share[models[j]] < share[m] || (share[models[j]] == share[m] && sum[models[j]] < sum[m])); j--)
                models[j+1] = models[j]
            models[j+1] = m
        }

        ## The fewest batches that fit the models, each into the batch where the sum of its time and memory shares
        ## stays the lowest (with the time of the jobs over the slots)
        for (n_batches = 1; n_batches <= n_models; n_batches++) {
            for (b = 1; b <= n_batches; b++) {
                bn[b] = bsum[b] = bmax[b] = 0
                bmodels[b] = ""
                btime_cap[b] = target
                bmem_cap[b] = node_mem
            }
            fits = 1
            for (i = 1; i <= n_models && fits; i++) {
                m = models[i]
                best = 0
                for (b = 1; b <= n_batches; b++) {
                    time_cap = (own_time[m] > btime_cap[b] ? own_time[m] : btime_cap[b])
                    if (bound(bn[b] + n[m], bsum[b] + sum[m], (max[m] > bmax[b] ? max[m] : bmax[b])) > time_cap) continue
                    cost = (bsum[b] + sum[m])/(slots*target)
                    if (node_mem) {
                        mem_cap = (own_mem[m] > bmem_cap[b] ? own_mem[m] : bmem_cap[b])
                        bmem = mem(b, m)
                        if (bmem > mem_cap) continue
                        cost += bmem/node_mem
                    }
                    if (!best || cost < best_cost) { best = b; best_cost = cost }
                }
                if (!best) { fits = 0; break }
                b = best
                if (own_time[m] > btime_cap[b]) btime_cap[b] = own_time[m]
                if (own_mem[m] > bmem_cap[b]) bmem_cap[b] = own_mem[m]
                bn[b] += n[m]
                bsum[b] += sum[m]
                if (max[m] > bmax[b]) bmax[b] = max[m]
                bmodels[b] = bmodels[b] (bmodels[b] == "" ? "" : "|") m
            }
            if (fits) break
        }

        printf "# runme_distributed.sh %s %s: NPROC=%d CPU_PERCENTAGE=%d (%d slots), NODE_TIME_LIMIT=%s, BATCH_TIME_TARGET=%d%%, TIME_MARGIN=%d%%, NODE_MEM_GB=%d, COMMIT=%s\n", \
            action, mode, nproc, cpu_percentage, slots, node_time_limit, batch_time_target, margin, node_mem, commit
        printf "# batch\ttime\tjobs/slots\tworst case\tmemory\tfilter\n"
        for (b = 1; b <= n_batches; b++) {
            t = time_limit(bound(bn[b], bsum[b], bmax[b]))
            worst = hours(bound(bn[b], bsum[b], bmax[b]))
            if (bound(bn[b], bsum[b], bmax[b]) > limit) worst = worst ", capped to " t
            printf "%d\t%s\t%d/%d\t%s\t%s\t^(%s)/\n", b, t, bn[b], slots, worst, (node_mem ? sprintf("%.0fG", mem(b, "")) : "-"), bmodels[b]
            node_secs += time_secs(t)
            n_jobs += bn[b]
        }
        ## As against a batch per model
        for (i = 1; i <= n_models; i++) {
            m = models[i]
            model_node_secs += time_secs(time_limit(bound(n[m], sum[m], max[m])))
        }
        printf "# total: %d batches, %d jobs, %d models; reserved %.0f node-hours (a batch per model: %.0f)\n", \
            n_batches, n_jobs, n_models, node_secs/3600, model_node_secs/3600
        if (over_jobs != "")
            printf "# WARNING: these jobs cannot finish within NODE_TIME_LIMIT if every explanation times out (they are killed with their batch, and --resume restarts them from scratch):%s\n", over_jobs
        if (over_mem_models != "")
            printf "# WARNING: the memory of these models alone is over NODE_MEM_GB:%s\n", over_mem_models
        if (n_margin_jobs)
            printf "# WARNING: %d jobs fit NODE_TIME_LIMIT only without TIME_MARGIN (up to %s), of the models:%s\n", \
                n_margin_jobs, hours(margin_max), margin_list
    }' action=$ACTION mode=$MODE commit=$(current_commit) nproc=$NPROC cpu_percentage=$CPU_PERCENTAGE node_time_limit=$NODE_TIME_LIMIT batch_time_target=$BATCH_TIME_TARGET -
}

## <filter> -> runme.sh --resume -n of the batch, locally
function batch_state {
    env -u WRAPPER FILTER="$1" "$RUNME" "$ACTION" "$MODE" --resume -n </dev/null 2>&1
}

## <filter> <time> -> submits the batch through WRAPPER (by runme.sh)
function submit_batch {
    local resume_opt=()
    (( $RESUME == 1 )) && resume_opt=(--resume)
    (( $RESUME == 2 )) && resume_opt=(--resume-failed)
    TIME=$2 FILTER="$1" "$RUNME" "$ACTION" "$MODE" "${resume_opt[@]}" </dev/null
}

if (( $RESUME )); then
    [[ -r $INDEX ]] || {
        printf "Cannot resume: no index of the batches %s\n" "$INDEX" >&2
        exit 1
    }
    printf "Index: %s\n\n" "$INDEX"
    cat "$INDEX"
    printf "\n"

    ## The batches resume with the slots that they were packed for
    NPROC=$(sed -n '1s/.* NPROC=\([0-9]*\) .*/\1/p' "$INDEX")
    export CPU_PERCENTAGE=$(sed -n '1s/.* CPU_PERCENTAGE=\([0-9]*\) .*/\1/p' "$INDEX")
    export CPUS=$NPROC

    ## Only the batches with remaining jobs (with --resume-failed, also those with failed ones)
    to_submit=()
    n_failed_total=0
    n_remaining_total=0
    while IFS=$'\t' read -r batch time jobs worst filter; do
        filter=${filter##*$'\t'}
        state=$(batch_state "$filter") || {
            printf "Batch %d: %s\n" $batch "$(tail -n 1 <<<"$state")" >&2
            exit 1
        }
        n_failed=$(awk '/^Failed:/ { print $2 }' <<<"$state")
        n_remaining=$(awk '/^Remaining:/ { print $2 }' <<<"$state")
        (( n_failed_total += n_failed, n_remaining_total += n_remaining ))
        printf "Batch %d: %d failed, %d remaining\n" $batch $n_failed $n_remaining
        [[ $DRY_RUN == 1 ]] && (( $n_failed + $n_remaining )) &&
            sed -n '/^\(Failed\|Remaining\) jobs:/,$p' <<<"$state" | sed '/./s/^/  /'
        (( $n_remaining || ($RESUME == 2 && $n_failed) )) && to_submit+=("$batch")
    done < <(read_batches "$INDEX")

    printf "\nTotal: %d failed, %d remaining; batches to resubmit: %s\n" \
        $n_failed_total $n_remaining_total "${to_submit[*]:-none}"
    (( $n_failed_total && $RESUME == 1 )) && printf "The failed jobs are not rerun by --resume, but by --resume-failed\n" >&2
    [[ $DRY_RUN == 1 ]] && exit 0
    (( ${#to_submit[@]} )) || exit 0
else
    ## A previous run of the action: its results are archived, or overwritten only on purpose
    (( $ARCHIVE || $OVERWRITE )) || [[ ! -e $INDEX ]] || {
        printf "A previous run of %s %s (%s): --archive[=<suffix>] archives the results of the mode first,\n--overwrite runs over them.\n" \
            "$ACTION" "$MODE" "$INDEX" >&2
        [[ $DRY_RUN == 1 ]] || exit 1
        printf "\n" >&2
    }

    ## All jobs of the mode, also those of the selected models that do not match FILTER
    jobs=$(env -u WRAPPER -u FILTER "$RUNME" "$ACTION" "$MODE" -l) || exit $?

    MODELS=$(while IFS=$'\t' read -r _ job_id _; do
        [[ -n $FILTER && ! $job_id =~ $FILTER ]] && continue
        cut -d/ -f1-2 <<<"$job_id"
    done <<<"$jobs" | sort -u)
    [[ -n $MODELS ]] || {
        printf "Nothing to run.\n" >&2
        exit 1
    }

    ESTIMATES=
    (( $NODE_MEM_GB )) && {
        ESTIMATES=$(cut -f2-4 <<<"$jobs" | "$PYTHON" "$CAV_DIR/lib/memory_estimates.py") || {
            printf "The memory estimates failed (PYTHON: %s); NODE_MEM_GB=0 packs without them\n" "$PYTHON" >&2
            exit 1
        }
        ## None, e.g. of the jobs of a tool without an estimate: packed by time only
        [[ -n $ESTIMATES ]] || NODE_MEM_GB=0
    }

    index=$(pack <<<"$jobs")
    printf "%s\n\n" "$index"

    (( $ARCHIVE )) && {
        archive_opts=()
        [[ -n $ARCHIVE_SUFFIX ]] && archive_opts+=(--suffix="$ARCHIVE_SUFFIX")
        [[ $DRY_RUN == 1 ]] && archive_opts+=(-n)
        env -u WRAPPER -u FILTER "$RUNME" archive "$MODE" "${archive_opts[@]}" </dev/null || exit $?
        printf "\n"
    }
    ## Of the selected models: the batches run all their jobs
    (( $OVERWRITE )) && {
        remove_opts=()
        [[ $DRY_RUN == 1 ]] && remove_opts+=(-n)
        removed=$(env -u WRAPPER FILTER="^($(paste -sd'|' <<<"$MODELS"))/" "$RUNME" "$ACTION" "$MODE" --only-remove-outputs \
            "${remove_opts[@]}" </dev/null) || exit $?
        printf "%s\n\n" "$(tail -n 1 <<<"$removed")"
    }
    [[ $DRY_RUN == 1 ]] && exit 0

    mkdir -p "$(dirname "$INDEX")" || exit 1
    [[ -e $INDEX ]] && mv "$INDEX" "${INDEX%.txt}.$(date +%Y%m%d_%H%M%S).txt"
    printf "%s\n" "$index" >"$INDEX"
    printf "Index: %s\n\n" "$INDEX"
fi

n_failed_submissions=0
while IFS=$'\t' read -r batch time jobs worst filter; do
    filter=${filter##*$'\t'}
    (( $RESUME )) && [[ " ${to_submit[*]} " != *" $batch "* ]] && continue

    printf "Batch %d (%s, %s jobs): %s\n" $batch $time "$jobs" "$filter"
    submit_batch "$filter" $time || {
        printf "Batch %d: the submission failed\n" $batch >&2
        (( ++n_failed_submissions ))
    }
done < <(read_batches "$INDEX")

(( $n_failed_submissions )) && {
    printf "\nFailed submissions: %d\n" $n_failed_submissions >&2
    exit 1
}
exit 0
