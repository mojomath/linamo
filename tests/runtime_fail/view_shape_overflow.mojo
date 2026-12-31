"""The size of the view wraps around to the size of the matrix."""

# EXPECT: Assert Error: `MatrixView` layout overruns its buffer

import linamo as la


def main() raises:
    var a = la.ones[Float64](1, 4)
    print(la.reshape_view(a, (1 << 62) + 1, 4)[1, 0])
