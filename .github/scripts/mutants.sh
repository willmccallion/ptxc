#!/usr/bin/env bash
# Tests the mutants of the changes in a diff, as docs/TESTING.md describes.
#
# usage: mutants.sh DIFF SHARD SHARDS OUT [TEST_TIMEOUT_SECONDS]
#
# The first pass tests this shard's mutants by their own crates' tests.
# Many crates are also tested from others, so the second pass tests the
# first pass's survivors, by name, by the whole workspace's tests. It takes
# no shard: `--iterate` drops caught mutants before `--shard` slices the
# list, so a sharded second pass would test another shard's mutants. A
# mutant survives if the first pass missed it and the second did not catch
# it; the name filter also selects every "delete field" mutant, which the
# second pass tests in vain. Writes OUT/survivors.txt; exits 1 if any.
set -euo pipefail

diff=$1 shard=$2 shards=$3 out=$4 timeout=${5:-1800}
excluded=(--exclude 'crates/cuda/**' --exclude 'crates/runtime/**' --exclude 'crates/bench/**')

# Runs cargo mutants; exits 2 (missed) and 3 (timeouts) are results, not errors.
mutants() {
    local status=0
    cargo mutants --in-diff "$diff" "${excluded[@]}" "$@" || status=$?
    case "$status" in
        0 | 2 | 3) ;;
        *) echo "cargo mutants failed with exit $status" >&2; exit "$status" ;;
    esac
}

mkdir -p "$out/first" "$out/second"
mutants --shard "$shard/$shards" -o "$out/first"
first_missed="$out/first/mutants.out/missed.txt"
survivors="$out/survivors.txt"
# A diff with no mutants, such as one only to tests, leaves no outcome files.
if [ -f "$first_missed" ]; then
    sort "$first_missed" > "$survivors"
else
    : > "$survivors"
fi

if [ -s "$survivors" ]; then
    pattern=$(python3 -c 'import re, sys
names = [line.rstrip("\n") for line in open(sys.argv[1]) if line.strip()]
print("^(" + "|".join(map(re.escape, names)) + ")$")' "$survivors")
    mutants -F "$pattern" --test-workspace=true --timeout "$timeout" -o "$out/second"
    caught=$(cat "$out/second/mutants.out/caught.txt" "$out/second/mutants.out/timeout.txt" | sort -u)
    comm -23 "$survivors" <(printf '%s\n' "$caught") > "$survivors.tmp"
    mv "$survivors.tmp" "$survivors"
fi

if [ -s "$survivors" ]; then
    echo "$(wc -l < "$survivors") mutants survived:" >&2
    cat "$survivors" >&2
    exit 1
fi
