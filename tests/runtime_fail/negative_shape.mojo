"""A negative size is refused before anything is allocated."""

# EXPECT: Assert Error: A shape cannot be negative

import linamo as la


def main() raises:
    print(la.rand[Float64](-2, 3))
