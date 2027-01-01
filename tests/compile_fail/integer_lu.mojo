"""Elimination over integers would truncate every quotient."""

# EXPECT: constraint failed: This routine divides, and integer division truncates.

import linamo as la


def main() raises:
    print(la.lu(la.matrix[Int64]([[1, 2], [3, 5]]))[1])
