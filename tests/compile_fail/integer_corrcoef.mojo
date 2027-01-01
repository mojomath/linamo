# EXPECT: Statistics need a floating-point element type
"""A correlation between -1 and 1 cannot be an integer."""

import linamo as la


def main() raises:
    print(la.corrcoef(la.matrix[Int64]([[1, 10], [2, 21], [3, 29]])))
