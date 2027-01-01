# EXPECT: `/` does not take integers
"""The same through a writable view."""

import linamo as la


def main() raises:
    var a = la.matrix[Int64]([[1, 2]])
    var v = a.view_mut()
    v /= 2
    print(a)
