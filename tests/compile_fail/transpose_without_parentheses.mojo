# EXPECT: add '()' to call 'T'
"""`T` is a method, and the compiler says so when the parentheses are missing."""

import linamo as la


def main() raises:
    var a = la.ones[Float64](2, 2)
    print(a.T @ a)
