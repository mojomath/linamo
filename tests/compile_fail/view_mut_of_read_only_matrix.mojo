"""A matrix that cannot be written has no writable view."""

# EXPECT: no matching method in call to 'view_mut'

import linamo as la


def double(a: la.Matrix[Float64]) raises:
    var v = a.view_mut()
    v *= 2.0


def main() raises:
    double(la.ones[Float64](2, 2))
