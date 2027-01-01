# EXPECT: `/` does not take integers
"""The matrix could not hold the quotient."""

import linamo as la


def main() raises:
    var a = la.matrix[Int64]([[1, 2]])
    a /= 2
    print(a)
