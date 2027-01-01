"""The division of `BInt` truncates as well."""

# EXPECT: constraint failed: Statistics are not defined over `BInt`

import linamo as la


def main() raises:
    print(la.corrcoef(la.matrix[la.BInt]([[1, 2], [3, 5]])))
