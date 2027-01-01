"""A normal draw is not an integer."""

# EXPECT: constraint failed: `randn` needs a floating-point element type

import linamo as la


def main() raises:
    print(la.randn[Int64](2, 2))
