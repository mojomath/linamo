"""`a += 1.0` keeps a view valid, but a later reassignment still ends it."""

# EXPECT: use of invalidated interior reference

import linamo as la


def main() raises:
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    var v = a[:, :]
    a += 1.0
    print(v)
    a = la.zeros[Float64](1, 1)
    print(v)
