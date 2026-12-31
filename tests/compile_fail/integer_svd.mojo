"""The result would be truncated to an integer."""

# EXPECT: constraint failed

import linamo as la


def main() raises:
    print(la.norm(la.svd(la.matrix[Int64]([[1, 2]]))[0]))
