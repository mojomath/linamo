"""The compiler cannot see that `+=` keeps the buffer."""

# EXPECT: use of invalidated interior reference

import linamo as la


def main() raises:
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    var v = a[:, :]
    a += a.copy()
    print(v)
