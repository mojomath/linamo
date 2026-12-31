"""A slice has no in-place operators."""

# EXPECT: no matching method in call to

import linamo as la


def main() raises:
    var a = la.zeros[Float64](2, 2)
    var v = a[:, :]
    v += 1.0
