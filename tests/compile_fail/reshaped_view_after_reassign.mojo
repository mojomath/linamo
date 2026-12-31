"""Nor is a view returned by a routine."""

# EXPECT: use of invalidated interior reference

import linamo as la


def main() raises:
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    var v = la.reshape_view(a, 1, 4)
    a = la.zeros[Float64](1, 1)
    print(v)
