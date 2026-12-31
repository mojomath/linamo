"""A slice is not usable after its matrix is reassigned."""

# EXPECT: use of invalidated interior reference

import linamo as la


def main() raises:
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    var v = a[0:2, 0:1]
    a = la.zeros[Float64](1, 1)
    print(v)
