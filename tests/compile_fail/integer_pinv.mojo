"""It calls svd."""

# EXPECT: constraint failed: pinv needs a floating-point element type

import linamo as la


def main() raises:
    print(la.pinv(la.matrix[Int64]([[1, 2], [3, 5]])))
