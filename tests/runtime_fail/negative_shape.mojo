"""A negative size is refused before anything is allocated."""

# EXPECT: Assert Error: `Matrix` layout overruns its buffer

import linamo as la


def main() raises:
    print(la.zeros[Float64](-2, 3))
