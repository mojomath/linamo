"""The number of elements fits in an `Int`, but the size in bytes does not."""

# EXPECT: Assert Error: The shape is too large

import linamo as la


def main() raises:
    print(la.empty[Float64](2**61, 1).nrows())
