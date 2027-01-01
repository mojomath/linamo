#!/bin/bash
# Checks the programs that must not work. Those in tests/compile_fail must be
# rejected by the compiler, and those in tests/runtime_fail must stop with an
# assertion in the default build, which is what users run. Each names the
# message it expects on its `# EXPECT:` line. A test that runs cannot check
# either, as it would not compile or would end the whole test file.
set -uo pipefail
cd "$(dirname "$0")/.."

check() {
    local f=$1 expected output
    expected=$(sed -n 's/^# EXPECT: //p' "$f")
    if [[ -z $expected ]]; then
        echo "FAIL  $f has no '# EXPECT:' line"
        return 1
    fi
    if output=$(pixi run mojo run -I src -I temp "$f" 2>&1); then
        echo "FAIL  $f was accepted"
        return 1
    fi
    # The program itself may hold one error only, or an unrelated mistake could
    # hide behind the expected message. One that has to run may hold none.
    local errors=0
    [[ $f == */compile_fail/* ]] && errors=1
    if ! grep -qF "$expected" <<< "$output" ||
        [[ $(grep -cE '\.mojo:[0-9]+:[0-9]+: error:' <<< "$output") -ne $errors ]]; then
        echo "FAIL  $f did not fail with this error alone: $expected"
        echo "$output"
        return 1
    fi
    echo "ok    $f is rejected"
}
export -f check

shopt -s nullglob
for dir in tests/compile_fail tests/runtime_fail; do
    programs=("$dir"/*.mojo)
    [[ ${#programs[@]} -gt 0 ]] || { echo "No programs in $dir" >&2; exit 1; }
done
files=(tests/compile_fail/*.mojo tests/runtime_fail/*.mojo)
printf '%s\n' "${files[@]}" | xargs -P "${JOBS:-3}" -n 1 bash -c 'check "$1"' _
