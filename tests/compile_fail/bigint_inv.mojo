"""The inverse of an integer matrix is made of fractions."""

# EXPECT: constraint failed: This routine divides, and `BigInt` division truncates.

import linamo as la


def main() raises:
    print(la.inv(la.matrix[la.BInt]([[2, 1], [1, 3]])))
