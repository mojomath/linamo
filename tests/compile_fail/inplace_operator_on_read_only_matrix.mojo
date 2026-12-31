"""A read-only matrix has no in-place operators, also not by their name."""

# EXPECT: no matching method in call to '__iadd__'

import linamo as la


def change(a: la.Matrix[Float64]) raises:
    a.__iadd__(1.0)


def main() raises:
    change(la.eye[Float64](2))
