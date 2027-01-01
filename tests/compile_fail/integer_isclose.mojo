"""Integers are exact, so `==` compares them."""

# EXPECT: constraint failed

import linamo as la


def main() raises:
    print(
        la.isclose(
            la.matrix[Int64]([[1, 2], [3, 5]]),
            la.matrix[Int64]([[1, 2], [3, 5]]),
        )
    )
