"""The element exists in the parent, but not in the view."""

# EXPECT: Assert Error: `MatrixView` index out of bounds

import linamo as la


def main() raises:
    var a = la.zeros[Float64](4, 4)
    var w = a.view_mut(Slice(0, 2), Slice(0, 2))
    w[0, 3] = 9.0
