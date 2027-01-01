# EXPECT: `sum` does not take a mask
"""The error tells how to count the true elements."""

import linamo as la


def main() raises:
    print(la.sum(la.ones[Float64](2, 2) > 0.5))
