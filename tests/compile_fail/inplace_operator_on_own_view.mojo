"""`a += v` with a view of `a` would read elements it already wrote."""

# EXPECT: aliasing values passed mutably to 'self' argument

import linamo as la


def main() raises:
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    a += a[:, :]
