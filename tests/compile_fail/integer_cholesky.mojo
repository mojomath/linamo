"""A Cholesky factor is not made of integers."""

# EXPECT: constraint failed: This routine divides, and integer division truncates.

import linamo as la


def main() raises:
    print(la.cholesky(la.matrix[Int64]([[4, 2], [2, 3]])))
