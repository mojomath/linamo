"""Iterating over a writable view gives read-only rows."""

# EXPECT: expression must be mutable in assignment

import linamo as la


def main() raises:
    var a = la.zeros[Float64](2, 2)
    var w = a.view_mut()
    for row in w:
        row[0, 0] = 1.0
