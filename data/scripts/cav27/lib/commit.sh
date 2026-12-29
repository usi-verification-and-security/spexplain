## The commit of the repository that results were made with, for runme.sh and runme_distributed.sh.
## Sourced by them, which set DATA_DIR.

## The short hash of the commit of the repository, with -dirty for uncommitted changes of the tracked files
## (unknown outside of a git repository);
## data/explanations is left out: it is a submodule, often a symlink (e.g. to the scratch filesystem),
## which some versions of git report as changed and others refuse with an error; a failing status counts as dirty
function current_commit {
    local commit changes
    commit=$(git -C "$DATA_DIR" rev-parse --short HEAD 2>/dev/null) || {
        printf "unknown"
        return
    }
    changes=$(git -C "$DATA_DIR" status --porcelain --untracked-files=no -- ':(top)' \
        ':(top,exclude)data/explanations' 2>/dev/null)
    (( $? )) || [[ -n $changes ]] && commit+=-dirty
    printf "%s" $commit
}
