"""Element types that have a conjugate, and those with a magnitude but no order.

`conj_transpose` and the statistics conjugate an element whose type conforms to
this trait, and leave any other element as it is, since a real number is its own
conjugate.

Neither trait is a requirement on every element type: `Float64` and `BigInt`
belong to other packages, so Linamo cannot declare a conformance for them.
"""


trait Conjugable(Copyable, Deinitable):
    """An element type whose conjugate differs from itself.

    Conform a type to this and `conj_transpose` conjugates it; leave it
    unconformed and `conj_transpose` is the plain transpose.
    """

    def conj(self) -> Self:
        """Returns the conjugate of this value.

        Returns:
            The conjugate.
        """
        ...


trait HasMagnitude(Copyable, Deinitable):
    """An element type that has a magnitude but no order.

    Elimination chooses its pivot by `larger_than` for such a type.
    """

    def larger_than(self, other: Self) -> Bool:
        """Returns whether this value has the larger magnitude.

        Any measure within a constant factor of the magnitude will do. A NaN
        should count as larger, so that it reaches the result.

        Args:
            other: The value to compare with.

        Returns:
            True if `|self| > |other|`.
        """
        ...
