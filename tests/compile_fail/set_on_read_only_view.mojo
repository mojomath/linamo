"""A slice is read-only, however the matrix was bound."""

# EXPECT: no matching method in call to

import linamo as la


def main() raises:
    var a = la.zeros[Float64](2, 2)
    a[:, :].set(1.0)
