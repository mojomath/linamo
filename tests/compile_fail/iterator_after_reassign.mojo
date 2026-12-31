"""Nor is a row iterator."""

# EXPECT: use of invalidated interior reference

import linamo as la


def main() raises:
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    var rows = a.rows()
    a = la.zeros[Float64](1, 1)
    for row in rows:
        print(row)
