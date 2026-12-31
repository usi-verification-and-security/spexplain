## The memory limit of a command, as timeout is its time limit, for the jobs of the other tools (verix/verix1.sh,
## cora/cora1.sh, see MEMOUT_PER of runme.sh). Sourced; needs Bash >= 5.1 (wait -n -p) and ps.

## The exit status of a command killed above the memory limit (as of timeout with SIGKILL)
MEMOUT_STATUS=$(( 128 + 9 ))

## <limit, e.g. 40G, 512M, or KB> -> KB
function memout_kb {
    local limit=$1
    case $limit in
    *G) printf "%d" $(( ${limit%G}*1024*1024 )) ;;
    *M) printf "%d" $(( ${limit%M}*1024 )) ;;
    *K) printf "%d" ${limit%K} ;;
    *[!0-9]*|'')
        printf "Unrecognized memory limit: %s\n" "$limit" >&2
        return 1
        ;;
    *)  printf "%d" $limit ;;
    esac
}

## <pid> -> the sum of the RSS (KB) of the process and its descendants, then their pids
function process_tree_rss {
    ps -e -o pid=,ppid=,rss= | awk -v root=$1 '
    { parent[$1] = $2; rss[$1] = $3 }
    END {
        tree[root] = 1
        do {
            added = 0
            for (p in parent) if (!(p in tree) && (parent[p] in tree)) { tree[p] = 1; added = 1 }
        } while (added)
        for (p in tree) { sum += rss[p]; pids = pids " " p }
        print sum + 0 pids
    }'
}

## Runs the command, and checks the memory of its process tree (the sum of the RSS) every second; above the limit,
## kills the whole tree and writes its peak to the memout file ('maxrss <KB> KB', as run1.sh).
## Without the limit, only runs the command.
## Returns the status of the command, MEMOUT_STATUS if killed above the limit.
## USAGE: memout <limit, e.g. 40G, or empty> <memout file> <command>...
function memout {
    local limit=$1
    local memout_file="$2"
    shift 2
    [[ -z $limit ]] && { "$@"; return; }

    local limit_kb
    limit_kb=$(memout_kb $limit) || return 1

    "$@" &
    local pid=$!
    local peak=0 rss pids sleep_pid done_pid status
    while true; do
        read -r rss pids < <(process_tree_rss $pid)
        (( $rss > $peak )) && peak=$rss
        if (( $rss > $limit_kb )); then
            kill -KILL $pids 2>/dev/null
            ## Without the notice of the shell that the command was killed
            { wait $pid; } 2>/dev/null
            mkdir -p "$(dirname "$memout_file")"
            printf "maxrss %d KB\n" $peak >"$memout_file"
            return $MEMOUT_STATUS
        fi

        ## A second, or until the command ends
        sleep 1 &
        sleep_pid=$!
        wait -n -p done_pid $pid $sleep_pid
        status=$?
        [[ $done_pid == $pid ]] && {
            kill $sleep_pid 2>/dev/null
            wait $sleep_pid 2>/dev/null
            return $status
        }
    done
}
