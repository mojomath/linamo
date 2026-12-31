"""A view is not usable after its matrix was a `mut` argument."""

# EXPECT: use of invalidated interior reference

import linamo as la


def replace(mut m: la.Matrix[Float64]) raises:
    m = la.zeros[Float64](1, 1)


def main() raises:
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    var v = a[:, :]
    replace(a)
    print(v)
