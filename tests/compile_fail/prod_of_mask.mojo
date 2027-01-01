# EXPECT: `prod` does not take a mask
"""The error comes from Linamo and not from inside the compiler."""

import linamo as la


def main() raises:
    print(la.prod(la.ones[Float64](2, 2) > 0.5))
