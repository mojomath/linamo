"""The result would be truncated to an integer."""

# EXPECT: constraint failed: `linspace` needs a floating-point element type

import linamo as la


def main() raises:
    print(la.linspace(0, 1, 5))
