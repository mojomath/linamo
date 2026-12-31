"""A least-squares solution of an integer matrix is not an integer."""

# EXPECT: constraint failed: This routine divides, and integer division truncates.

import linamo as la


def main() raises:
    var a = la.matrix[Int64]([[2, 1], [1, 3]])
    print(la.lstsq(a, a))
