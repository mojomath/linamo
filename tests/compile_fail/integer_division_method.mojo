# EXPECT: `/` does not take integers
"""The element-wise quotient of two matrices."""

import linamo as la


def main() raises:
    var a = la.matrix[Int32]([[1, 2]])
    print(a.div(a))
