# EXPECT: `sum` does not take a mask
"""Counting along an axis needs the same conversion."""

import linamo as la


def main() raises:
    print(la.sum(la.ones[Float64](2, 2) > 0.5, 0))
