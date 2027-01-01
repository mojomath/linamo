"""
Compile-time facts about a matrix element type.
"""

from std.sys import simd_width_of

from decimo import BigInt, Numeric


def dtype_of[T: AnyType]() -> DType:
    """Returns the `DType` behind a scalar element type.

    `Scalar[d]` is the element type and `d` is the dtype behind it, and most of
    the library moves in that direction: a routine written against
    `Matrix[Scalar[d]]` has `d` inferred for it. This is the other direction,
    for the one place that needs it --- `StaticMatrix`, whose buffer is a
    single SIMD register and so has to name the dtype where the field is
    declared, while its parameter stays an element type like every other
    matrix type's.

    A type that is not a scalar is a compile error rather than a wrong answer.

    Parameters:
        T: The element type. Must be some `Scalar[d]`.

    Returns:
        The `d` for which `T` is `Scalar[d]`.
    """
    comptime if T == Scalar[DType.bool]:
        return DType.bool
    elif T == Int8:
        return DType.int8
    elif T == UInt8:
        return DType.uint8
    elif T == Int16:
        return DType.int16
    elif T == UInt16:
        return DType.uint16
    elif T == Int32:
        return DType.int32
    elif T == UInt32:
        return DType.uint32
    elif T == Int64:
        return DType.int64
    elif T == UInt64:
        return DType.uint64
    elif T == Int128:
        return DType.int128
    elif T == UInt128:
        return DType.uint128
    elif T == Int256:
        return DType.int256
    elif T == UInt256:
        return DType.uint256
    elif T == Int:
        return DType.int
    elif T == UInt:
        return DType.uint
    elif T == BFloat16:
        return DType.bfloat16
    elif T == Float16:
        return DType.float16
    elif T == Float32:
        return DType.float32
    elif T == Float64:
        return DType.float64
    else:
        comptime assert False, (
            "This needs a scalar element type, such as `Float64`."
            " `StaticMatrix` holds nothing else. Linear algebra on a `Matrix`"
            " also takes the types that conform to `Numeric` and have an order"
            " or a magnitude."
        )


def native_width[dtype: DType]() -> Int:
    """Returns how many elements a SIMD register holds, and at least 1.

    `simd_width_of` is 0 for the 256-bit integers.
    """
    return max(1, simd_width_of[dtype]())


def divides[T: AnyType]() -> Bool:
    """Whether `/` gives the quotient, rather than truncating it."""
    comptime if conforms_to(T, Numeric):
        return T != BigInt
    else:
        return dtype_of[T]().is_floating_point()


def check_quotient[T: AnyType]():
    """Refuses integers and masks for the element-wise `/`."""
    comptime assert divides[T](), (
        "`/` does not take integers, as it would truncate the quotient. Write"
        " `//` for floor division, or convert the matrix first:"
        " `a.astype[Float64]()` for an integer dtype, `Rational` or `Decimal`"
        " elements for `BInt`."
    )
