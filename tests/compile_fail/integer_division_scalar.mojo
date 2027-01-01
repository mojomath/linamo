# EXPECT: `/` does not take integers
"""The quotient would be truncated."""

import linamo as la


def main() raises:
    print(la.matrix[Int64]([[1, 2]]) / 2)
