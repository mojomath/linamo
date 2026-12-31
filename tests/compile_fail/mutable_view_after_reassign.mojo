"""Nor is a mutable view."""

# EXPECT: use of invalidated interior reference

import linamo as la


def main() raises:
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    var v = a.view_mut(Slice(0, 2), Slice(0, 1))
    a = la.zeros[Float64](1, 1)
    la.fill(v, 1.0)
