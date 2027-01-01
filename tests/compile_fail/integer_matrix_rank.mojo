"""It calls svd."""

# EXPECT: constraint failed: matrix_rank needs a floating-point element type

import linamo as la


def main() raises:
    print(la.matrix_rank(la.matrix[Int64]([[1, 2], [3, 5]])))
