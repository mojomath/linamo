"""The constructor that fills with zeros checks the size as well."""

# EXPECT: Assert Error: The shape is too large

import linamo as la


def main() raises:
    print(la.Matrix[Float64](1 << 32, 1 << 32, 1 << 32, 1).nrows())
