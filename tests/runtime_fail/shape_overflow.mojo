"""The product of the two sizes wraps around to zero."""

# EXPECT: Assert Error: `Matrix` layout overruns its buffer

import linamo as la


def main() raises:
    print(la.zeros[Float64](1 << 32, 1 << 32).nrows())
