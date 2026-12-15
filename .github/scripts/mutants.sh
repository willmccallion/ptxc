#!/usr/bin/env bash
# Tests the mutants of the changes in a diff in two passes, as
# docs/TESTING.md describes.
#
#   mutants.sh first DIFF SHARD SHARDS OUT
#   mutants.sh second DIFF SHARD SHARDS OUT FIRST_OUT...
#
# The first pass tests shard SHARD of SHARDS by each mutant's own crate's
# tests. Many crates are also tested from others, so the second pass tests
# the survivors again by the whole workspace's tests. It reads every first
# pass's outcomes and skips the mutants they caught (`--iterate`); since
# each shard reads the same outcomes, `--shard` slices the same remaining
# list in each. The second pass writes OUT/survivors.txt and exits 1 if it
# lists any.
set -euo pipefail

workspace_test_timeout_seconds=1800

# Runs cargo mutants on DIFF's changes, leaving out the GPU crates, whose
# mutants only a GPU catches; exits 2 (missed) and 3 (timeouts) are results.
mutants() {
    local diff=$1 status=0
    shift
    cargo mutants --in-diff "$diff" \
        --exclude 'crates/cuda/**' --exclude 'crates/runtime/**' --exclude 'crates/bench/**' \
        "$@" || status=$?
    case "$status" in
        0 | 2 | 3) ;;
        *) echo "cargo mutants failed with exit $status" >&2; exit "$status" ;;
    esac
}

# Gathers the mutants the first passes in FIRST_OUT... caught, timed out or
# could not build into OUT's outcomes, which `--iterate` skips.
gather_settled() {
    local out=$1 kind first
    shift
    mkdir -p "$out/mutants.out"
    for kind in caught timeout unviable; do
        for first in "$@"; do
            cat "$first/mutants.out/$kind.txt" 2>/dev/null || true
        done | sort -u > "$out/mutants.out/$kind.txt"
    done
    : > "$out/mutants.out/missed.txt"
}

command=$1 diff=$2 shard=$3 shards=$4 out=$5
shift 5
case "$command" in
    first)
        mkdir -p "$out"
        mutants "$diff" --shard "$shard/$shards" -o "$out"
        ;;
    second)
        gather_settled "$out" "$@"
        mutants "$diff" --iterate --shard "$shard/$shards" --test-workspace=true \
            --timeout "$workspace_test_timeout_seconds" -o "$out"
        # A diff with no mutants, such as one only to tests, leaves no outcomes.
        sort "$out/mutants.out/missed.txt" 2>/dev/null > "$out/survivors.txt" || : > "$out/survivors.txt"
        if [ -s "$out/survivors.txt" ]; then
            echo "$(wc -l < "$out/survivors.txt") mutants survived:" >&2
            cat "$out/survivors.txt" >&2
            exit 1
        fi
        ;;
    *)
        echo "usage: mutants.sh first|second DIFF SHARD SHARDS OUT [FIRST_OUT...]" >&2
        exit 64
        ;;
esac
