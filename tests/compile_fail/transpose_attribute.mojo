# EXPECT: has no attribute 'T'
"""`T` is not the element parameter, or `A.T()` would be the number zero."""

import linamo as la


def main() raises:
    print(la.ones[Float64](2, 2).T())
