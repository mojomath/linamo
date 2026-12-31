#!/bin/bash
# Checks that every program in tests/compile_fail is rejected by the compiler,
# with the message named on its `# EXPECT:` line. A test that runs cannot check
# this, as it would not compile.
set -euo pipefail
cd "$(dirname "$0")/.."

for f in tests/compile_fail/*.mojo; do
    expected=$(sed -n 's/^# EXPECT: //p' "$f")
    if [[ -z $expected ]]; then
        echo "$f has no '# EXPECT:' line" >&2
        exit 1
    fi
    if output=$(pixi run mojo run -I src -I temp "$f" 2>&1); then
        echo "$f compiled, but it should not" >&2
        exit 1
    fi
    if ! grep -qF "error: $expected" <<< "$output"; then
        echo "$f failed without the expected error: $expected" >&2
        echo "$output" >&2
        exit 1
    fi
    echo "Rejected as expected: $f"
done
