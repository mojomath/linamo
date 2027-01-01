# EXPECT: `/` does not take integers
"""The same with the number on the left."""

import linamo as la


def main() raises:
    print(2 / la.matrix[Int64]([[1, 2]]))
