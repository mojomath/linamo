"""The size check leaves room for elements larger than a machine number."""

# EXPECT: Assert Error: The shape is too large

import linamo as la


def main() raises:
    # A `Rational` takes 176 bytes, and 176 times this count is 2**64 + 160.
    print(la.zeros[la.Rational](104811045873349726, 1).nrows())
