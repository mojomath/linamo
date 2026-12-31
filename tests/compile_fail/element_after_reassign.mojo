"""Nor is a reference to an element."""

# EXPECT: use of invalidated interior reference

import linamo as la


def main() raises:
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    ref e = a[1, 1]
    a = la.zeros[Float64](1, 1)
    print(e)
