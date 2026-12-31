"""`empty` refuses a negative size before it allocates."""

# EXPECT: Assert Error: A shape cannot be negative

import linamo as la


def main() raises:
    print(la.empty[Float64](-2, 3).nrows())
