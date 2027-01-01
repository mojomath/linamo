"""The result would be truncated to an integer."""

# EXPECT: constraint failed: Statistics need a floating-point element type

import linamo as la


def main() raises:
    print(la.variance(la.matrix[Int64]([[1, 2], [3, 5]]), 0))
