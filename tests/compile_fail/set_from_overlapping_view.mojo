"""The source would be read while it is being written."""

# EXPECT: aliasing values passed mutably to 'self' argument

import linamo as la


def main() raises:
    var a = la.zeros[Float64](3, 3)
    a.view_mut(Slice(0, 2), Slice(0, 3)).set(a[1:3, :])
