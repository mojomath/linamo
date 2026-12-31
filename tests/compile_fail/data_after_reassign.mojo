"""The span from `data()` is not usable after a reassignment."""

# EXPECT: use of invalidated interior reference

import linamo as la


def main() raises:
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    var d = a.data()
    a = la.zeros[Float64](1, 1)
    print(d[3])
