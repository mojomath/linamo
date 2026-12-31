"""Elimination over integers would truncate every quotient."""

# EXPECT: constraint failed: This routine divides, and integer division truncates.

import linamo as la


def main() raises:
    print(la.det(la.matrix[Int64]([[2, 1], [1, 3]])))
