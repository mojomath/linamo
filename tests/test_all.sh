#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")/.."

# Linamo does not compile without decimo --- the matrix types name
# `decimo.Numeric` --- so `tools/ensure_decimo.sh` has to have run. It normally
# finds decimo in the pixi environment and leaves `temp/` empty; `temp/` holds a
# precompiled `decimo.mojoc` only when building against a local or pinned
# checkout. Either way the directory's absence means the task never ran.
if [[ ! -d temp ]]; then
    echo "decimo has not been resolved. Run 'pixi run decimo' first." >&2
    exit 1
fi

# Every file runs even if an earlier one fails, JOBS files at a time. One takes
# up to about 1 GB of memory, most of it in the compiler.
export JOBS=${JOBS:-3}

run_one() {
    local output
    if output=$(pixi run mojo run -I src -I temp -D ASSERT=all "$1" 2>&1) &&
        grep -qE 'Summary .* [1-9][0-9]* tests run' <<< "$output"; then
        echo "ok    $1"
    else
        echo "FAIL  $1"
        echo "$output"
        return 1
    fi
}
export -f run_one

files=$(find tests -name "test_*.mojo" -type f | sort)
[[ -n $files ]] || { echo "No test files found" >&2; exit 1; }

failed=0
# `mojo run` checks a function only when a test calls it. This checks them all.
pixi run mojo precompile -I temp -o "$(mktemp -d)/linamo.mojoc" src/linamo ||
    { echo "FAIL  src/linamo does not compile"; failed=1; }
xargs -P "$JOBS" -n 1 bash -c 'run_one "$1"' _ <<< "$files" || failed=1
bash ./tests/test_rejected.sh || failed=1

if [[ $failed -ne 0 ]]; then
    echo "Some tests failed: see the lines marked FAIL above." >&2
    exit 1
fi
echo "All tests passed!"
