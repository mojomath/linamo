"""A Householder reflection has no integer form."""

# EXPECT: constraint failed: This routine divides, and integer division truncates.

import linamo as la


def main() raises:
    print(la.qr(la.matrix[Int64]([[2, 1], [1, 3]]))[1])
