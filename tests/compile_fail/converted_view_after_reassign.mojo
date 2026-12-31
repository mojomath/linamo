"""Nor is a view made by the implicit conversion."""

# EXPECT: use of invalidated interior reference

import linamo as la


def main() raises:
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    var v: la.MatrixView[Float64, _] = a
    a = la.zeros[Float64](1, 1)
    print(v)
