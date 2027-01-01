# EXPECT: `/` does not take integers
"""The division of a `BInt` truncates as well."""

import linamo as la


def main() raises:
    print(la.ones[la.BInt](2, 2) / la.BInt(2))
