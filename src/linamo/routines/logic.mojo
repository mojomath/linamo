"""
Defines logical and comparison routines for matrices.

Element-wise comparisons take two operands of the same `dtype` and return a
`Matrix[Scalar[DType.bool]]` of the same shape — the NumPy convention, where `a > b`
is a mask rather than a single verdict. `Matrix` therefore does not conform to
`EqualityComparable`: `a == b` is an element-wise mask, and asking whether two
matrices are wholly identical is a separate question (see
`utils/test_utils.mojo`).
"""

from std.math import isfinite, isnan
from std.sys import size_of

from decimo import Numeric

from linamo.routines.functional import (
    check_axis,
    check_same_shape,
    lane_count,
    lane_view,
    lanes_to_matrix,
)
from linamo.routines.math import (
    _elementwise_numeric,
    _elementwise_view,
    _scalar_elementwise_numeric,
    _scalar_elementwise_view,
)
from linamo.types.matrix import Matrix
from linamo.types.matrix_view import MatrixView


def _equal_element[
    T: Equatable & Copyable & Deinitable
](a: T, b: T) raises -> Scalar[DType.bool]:
    return a == b


def _not_equal_element[
    T: Equatable & Copyable & Deinitable
](a: T, b: T) raises -> Scalar[DType.bool]:
    return a != b


# ===---------------------------------------------------------------------- ===#
# Element-wise comparisons
# ===---------------------------------------------------------------------- ===#
# One signature per comparison, plus one scalar form. A `Matrix` operand
# converts implicitly to a read-only `MatrixView`, mirroring the layout of
# `routines/math.mojo`. All return `Matrix[Scalar[DType.bool]]`.


# --------------------------------------------------------------------------- #
# greater
# --------------------------------------------------------------------------- #


def greater[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
) raises -> Matrix[Scalar[DType.bool]]:
    """Element-wise greater-than comparison, `a > b`.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, of the same shape.

    Returns:
        A mask that is True where `a > b`.

    Raises:
        ValueError: If the shapes differ.
    """
    return _elementwise_view[out=DType.bool, func=Scalar[dtype].__gt__](a, b)


def greater[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _], b: Scalar[dtype]) raises Never -> Matrix[
    Scalar[DType.bool]
]:
    """Element-wise greater-than comparison of a matrix view against a scalar.

    Args:
        a: The matrix or view.
        b: The number to combine with every element.

    Returns:
        A mask that is True where `a > b`.
    """
    return _scalar_elementwise_view[out=DType.bool, func=Scalar[dtype].__gt__](
        a, b
    )


# --------------------------------------------------------------------------- #
# greater_equal
# --------------------------------------------------------------------------- #


def greater_equal[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
) raises -> Matrix[Scalar[DType.bool]]:
    """Element-wise greater-than-or-equal comparison, `a >= b`.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, of the same shape.

    Returns:
        A mask that is True where `a >= b`.

    Raises:
        ValueError: If the shapes differ.
    """
    return _elementwise_view[out=DType.bool, func=Scalar[dtype].__ge__](a, b)


def greater_equal[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _], b: Scalar[dtype]) raises Never -> Matrix[
    Scalar[DType.bool]
]:
    """Element-wise greater-than-or-equal comparison of a matrix view against a scalar.

    Args:
        a: The matrix or view.
        b: The number to combine with every element.

    Returns:
        A mask that is True where `a >= b`.
    """
    return _scalar_elementwise_view[out=DType.bool, func=Scalar[dtype].__ge__](
        a, b
    )


# --------------------------------------------------------------------------- #
# less
# --------------------------------------------------------------------------- #


def less[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
) raises -> Matrix[Scalar[DType.bool]]:
    """Element-wise less-than comparison, `a < b`.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, of the same shape.

    Returns:
        A mask that is True where `a < b`.

    Raises:
        ValueError: If the shapes differ.
    """
    return _elementwise_view[out=DType.bool, func=Scalar[dtype].__lt__](a, b)


def less[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _], b: Scalar[dtype]) raises Never -> Matrix[
    Scalar[DType.bool]
]:
    """Element-wise less-than comparison of a matrix view against a scalar.

    Args:
        a: The matrix or view.
        b: The number to combine with every element.

    Returns:
        A mask that is True where `a < b`.
    """
    return _scalar_elementwise_view[out=DType.bool, func=Scalar[dtype].__lt__](
        a, b
    )


# --------------------------------------------------------------------------- #
# less_equal
# --------------------------------------------------------------------------- #


def less_equal[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
) raises -> Matrix[Scalar[DType.bool]]:
    """Element-wise less-than-or-equal comparison, `a <= b`.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, of the same shape.

    Returns:
        A mask that is True where `a <= b`.

    Raises:
        ValueError: If the shapes differ.
    """
    return _elementwise_view[out=DType.bool, func=Scalar[dtype].__le__](a, b)


def less_equal[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _], b: Scalar[dtype]) raises Never -> Matrix[
    Scalar[DType.bool]
]:
    """Element-wise less-than-or-equal comparison of a matrix view against a scalar.

    Args:
        a: The matrix or view.
        b: The number to combine with every element.

    Returns:
        A mask that is True where `a <= b`.
    """
    return _scalar_elementwise_view[out=DType.bool, func=Scalar[dtype].__le__](
        a, b
    )


# --------------------------------------------------------------------------- #
# equal
# --------------------------------------------------------------------------- #


def equal[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
) raises -> Matrix[Scalar[DType.bool]]:
    """Element-wise equality comparison, `a == b`.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, of the same shape.

    Returns:
        A mask that is True where `a == b`.

    Raises:
        ValueError: If the shapes differ.
    """
    return _elementwise_view[out=DType.bool, func=Scalar[dtype].__eq__](a, b)


def equal[
    T: Numeric & Equatable, //
](a: MatrixView[T, _], b: MatrixView[T, _]) raises -> Matrix[
    Scalar[DType.bool]
]:
    """Element-wise comparison, `a == b`, of exact or complex matrices.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, of the same shape.

    Returns:
        A mask that is True where `a == b`.

    Raises:
        ValueError: If the shapes differ.
    """
    return _elementwise_numeric[func=_equal_element[T]](a, b)


def equal[
    T: Numeric & Equatable, //
](a: MatrixView[T, _], b: T) raises -> Matrix[Scalar[DType.bool]]:
    """Element-wise comparison of an exact or complex matrix with a value.

    Args:
        a: The matrix or view.
        b: The number to combine with every element.

    Returns:
        A mask that is True where `a == b`.
    """
    return _scalar_elementwise_numeric[func=_equal_element[T]](a, b)


def equal[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _], b: Scalar[dtype]) raises Never -> Matrix[
    Scalar[DType.bool]
]:
    """Element-wise equality comparison of a matrix view against a scalar.

    Args:
        a: The matrix or view.
        b: The number to combine with every element.

    Returns:
        A mask that is True where `a == b`.
    """
    return _scalar_elementwise_view[out=DType.bool, func=Scalar[dtype].__eq__](
        a, b
    )


# --------------------------------------------------------------------------- #
# not_equal
# --------------------------------------------------------------------------- #


def not_equal[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
) raises -> Matrix[Scalar[DType.bool]]:
    """Element-wise inequality comparison, `a != b`.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, of the same shape.

    Returns:
        A mask that is True where `a != b`.

    Raises:
        ValueError: If the shapes differ.
    """
    return _elementwise_view[out=DType.bool, func=Scalar[dtype].__ne__](a, b)


def not_equal[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _], b: Scalar[dtype]) raises Never -> Matrix[
    Scalar[DType.bool]
]:
    """Element-wise inequality comparison of a matrix view against a scalar.

    Args:
        a: The matrix or view.
        b: The number to combine with every element.

    Returns:
        A mask that is True where `a != b`.
    """
    return _scalar_elementwise_view[out=DType.bool, func=Scalar[dtype].__ne__](
        a, b
    )


def not_equal[
    T: Numeric & Equatable, //
](a: MatrixView[T, _], b: MatrixView[T, _]) raises -> Matrix[
    Scalar[DType.bool]
]:
    """Element-wise comparison, `a != b`, of exact or complex matrices.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, of the same shape.

    Returns:
        A mask that is True where `a != b`.

    Raises:
        ValueError: If the shapes differ.
    """
    return _elementwise_numeric[func=_not_equal_element[T]](a, b)


def not_equal[
    T: Numeric & Equatable, //
](a: MatrixView[T, _], b: T) raises -> Matrix[Scalar[DType.bool]]:
    """Element-wise comparison of an exact or complex matrix with a value.

    Args:
        a: The matrix or view.
        b: The number to combine with every element.

    Returns:
        A mask that is True where `a != b`.
    """
    return _scalar_elementwise_numeric[func=_not_equal_element[T]](a, b)


# ===---------------------------------------------------------------------- ===#
# Approximate comparison
# ===---------------------------------------------------------------------- ===#
# `isclose` answers the question `equal` cannot: whether two floating-point
# results agree to within a tolerance. `allclose` is that mask reduced with
# `all`, but it is written as its own walk so that it can stop at the first
# element that fails rather than allocate one bool per element first.


def _isclose_element[
    dtype: DType
](
    a: Scalar[dtype],
    b: Scalar[dtype],
    rtol: Scalar[dtype],
    atol: Scalar[dtype],
    equal_nan: Bool,
) -> Scalar[DType.bool]:
    """Tests one pair of elements for closeness, following NumPy.

    The tolerance test is `|a - b| <= atol + rtol * |b|`, asymmetric in the
    operands exactly as NumPy's is: `b` is read as the reference value.

    Non-finite operands never reach that test. Two equal infinities are close
    and opposite ones are not, which is what `a == b` already says, whereas
    `inf - inf` is a NaN that compares false against every tolerance. A NaN is
    close to nothing at all, itself included, unless `equal_nan` is set.
    """
    var a_nan = Bool(isnan(a))
    var b_nan = Bool(isnan(b))
    if a_nan or b_nan:
        return Scalar[DType.bool](equal_nan and a_nan and b_nan)
    if not Bool(isfinite(a)) or not Bool(isfinite(b)):
        return a == b
    return abs(a - b) <= atol + rtol * abs(b)


def isclose[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
    *,
    rtol: Scalar[dtype] = 1e-5,
    atol: Scalar[dtype] = 1e-8,
    equal_nan: Bool = False,
) raises -> Matrix[Scalar[DType.bool]]:
    """Returns an element-wise mask of `|a - b| <= atol + rtol * |b|`.

    Parameters:
        dtype: The data type of the matrix elements. Must be floating-point.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, read as the reference operand.
        rtol: The relative tolerance, as a fraction of `|b|`.
        atol: The absolute tolerance, which is what decides the comparison
            when `b` is at or near zero.
        equal_nan: Whether a NaN counts as close to a NaN.

    Returns:
        A boolean matrix of the same shape.

    Raises:
        ValueError: If the two operands have different shapes.
    """
    comptime assert dtype.is_floating_point(), (
        "isclose and allclose require a floating-point dtype: integers are"
        " exact, so `equal` is the comparison for them"
    )
    check_same_shape(a, b)
    var mask = List[Scalar[DType.bool]](capacity=a.size())
    for i in range(a.nrows()):
        for j in range(a.ncols()):
            mask.append(
                _isclose_element(a[i, j], b[i, j], rtol, atol, equal_nan)
            )
    return Matrix(mask^, a.nrows(), a.ncols())


def isclose[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
    b: Scalar[dtype],
    *,
    rtol: Scalar[dtype] = 1e-5,
    atol: Scalar[dtype] = 1e-8,
    equal_nan: Bool = False,
) raises Never -> Matrix[Scalar[DType.bool]]:
    """Returns an element-wise mask of closeness to a single value.

    Parameters:
        dtype: The data type of the matrix elements. Must be floating-point.

    Args:
        a: The matrix or view to test.
        b: The reference value.
        rtol: The relative tolerance, as a fraction of `|b|`.
        atol: The absolute tolerance, which is what decides the comparison
            when `b` is zero.
        equal_nan: Whether a NaN element counts as close to a NaN reference.

    Returns:
        A boolean matrix of the same shape as `a`.
    """
    comptime assert dtype.is_floating_point(), (
        "isclose and allclose require a floating-point dtype: integers are"
        " exact, so `equal` is the comparison for them"
    )
    var mask = List[Scalar[DType.bool]](capacity=a.size())
    for i in range(a.nrows()):
        for j in range(a.ncols()):
            mask.append(_isclose_element(a[i, j], b, rtol, atol, equal_nan))
    return Matrix(mask^, a.nrows(), a.ncols())


def allclose[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
    *,
    rtol: Scalar[dtype] = 1e-5,
    atol: Scalar[dtype] = 1e-8,
    equal_nan: Bool = False,
) raises -> Bool:
    """Returns True if every pair of elements is close.

    True for an empty operand, as in NumPy: there is no element that fails.

    Parameters:
        dtype: The data type of the matrix elements. Must be floating-point.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, read as the reference operand.
        rtol: The relative tolerance, as a fraction of `|b|`.
        atol: The absolute tolerance.
        equal_nan: Whether a NaN counts as close to a NaN.

    Returns:
        True if no pair of elements falls outside the tolerance.

    Raises:
        ValueError: If the two operands have different shapes.
    """
    comptime assert dtype.is_floating_point(), (
        "isclose and allclose require a floating-point dtype: integers are"
        " exact, so `equal` is the comparison for them"
    )
    check_same_shape(a, b)
    for i in range(a.nrows()):
        for j in range(a.ncols()):
            if not _isclose_element(a[i, j], b[i, j], rtol, atol, equal_nan):
                return False
    return True


def allclose[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
    b: Scalar[dtype],
    *,
    rtol: Scalar[dtype] = 1e-5,
    atol: Scalar[dtype] = 1e-8,
    equal_nan: Bool = False,
) -> Bool:
    """Returns True if every element is close to a single value.

    True for an empty operand, as in NumPy.

    Parameters:
        dtype: The data type of the matrix elements. Must be floating-point.

    Args:
        a: The matrix or view to test.
        b: The reference value.
        rtol: The relative tolerance, as a fraction of `|b|`.
        atol: The absolute tolerance.
        equal_nan: Whether a NaN element counts as close to a NaN reference.

    Returns:
        True if no element falls outside the tolerance.
    """
    comptime assert dtype.is_floating_point(), (
        "isclose and allclose require a floating-point dtype: integers are"
        " exact, so `equal` is the comparison for them"
    )
    for i in range(a.nrows()):
        for j in range(a.ncols()):
            if not _isclose_element(a[i, j], b, rtol, atol, equal_nan):
                return False
    return True


# ===---------------------------------------------------------------------- ===#
# Logical connectives
# ===---------------------------------------------------------------------- ===#
# These are the element-wise connectives, not the bitwise ones: an operand of
# any dtype is read for truthiness first, so `logical_and` on two float
# matrices asks whether both entries are non-zero, and on two masks it is the
# ordinary conjunction. That is NumPy's `logical_*` rather than its `&`.
#
# Each is a kernel handed to the comparison cores above, so the strided and
# vectorised paths are the ones the comparisons already use.


def _logical_and_element[
    dtype: DType
](a: Scalar[dtype], b: Scalar[dtype]) -> Scalar[DType.bool]:
    """Conjunction of the truthiness of two elements."""
    var zero = Scalar[dtype](0)
    return (a != zero) & (b != zero)


def _logical_or_element[
    dtype: DType
](a: Scalar[dtype], b: Scalar[dtype]) -> Scalar[DType.bool]:
    """Disjunction of the truthiness of two elements."""
    var zero = Scalar[dtype](0)
    return (a != zero) | (b != zero)


def _logical_xor_element[
    dtype: DType
](a: Scalar[dtype], b: Scalar[dtype]) -> Scalar[DType.bool]:
    """Exclusive disjunction of the truthiness of two elements."""
    var zero = Scalar[dtype](0)
    return (a != zero) ^ (b != zero)


def logical_and[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
) raises -> Matrix[Scalar[DType.bool]]:
    """Element-wise conjunction: True where both operands are non-zero.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, of the same shape.

    Returns:
        A mask that is True where both operands are non-zero.

    Raises:
        ValueError: If the shapes differ.
    """
    return _elementwise_view[out=DType.bool, func=_logical_and_element[dtype]](
        a, b
    )


def logical_and[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _], b: Scalar[dtype]) raises Never -> Matrix[
    Scalar[DType.bool]
]:
    """Element-wise conjunction of a matrix view with a single value.

    Args:
        a: The matrix or view.
        b: The number to combine with every element.

    Returns:
        A mask that is True where both operands are non-zero.
    """
    return _scalar_elementwise_view[
        out=DType.bool, func=_logical_and_element[dtype]
    ](a, b)


def logical_or[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
) raises -> Matrix[Scalar[DType.bool]]:
    """Element-wise disjunction: True where either operand is non-zero.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, of the same shape.

    Returns:
        A mask that is True where at least one operand is non-zero.

    Raises:
        ValueError: If the shapes differ.
    """
    return _elementwise_view[out=DType.bool, func=_logical_or_element[dtype]](
        a, b
    )


def logical_or[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _], b: Scalar[dtype]) raises Never -> Matrix[
    Scalar[DType.bool]
]:
    """Element-wise disjunction of a matrix view with a single value.

    Args:
        a: The matrix or view.
        b: The number to combine with every element.

    Returns:
        A mask that is True where at least one operand is non-zero.
    """
    return _scalar_elementwise_view[
        out=DType.bool, func=_logical_or_element[dtype]
    ](a, b)


def logical_xor[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
) raises -> Matrix[Scalar[DType.bool]]:
    """Element-wise exclusive disjunction: True where exactly one is non-zero.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, of the same shape.

    Returns:
        A mask that is True where exactly one operand is non-zero.

    Raises:
        ValueError: If the shapes differ.
    """
    return _elementwise_view[out=DType.bool, func=_logical_xor_element[dtype]](
        a, b
    )


def logical_xor[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _], b: Scalar[dtype]) raises Never -> Matrix[
    Scalar[DType.bool]
]:
    """Element-wise exclusive disjunction with a single value.

    Args:
        a: The matrix or view.
        b: The number to combine with every element.

    Returns:
        A mask that is True where exactly one operand is non-zero.
    """
    return _scalar_elementwise_view[
        out=DType.bool, func=_logical_xor_element[dtype]
    ](a, b)


def logical_not[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _]) raises Never -> Matrix[Scalar[DType.bool]]:
    """Element-wise negation: True where the operand is zero.

    Negating truthiness is testing against zero, so this is the scalar
    equality kernel with zero on the right; it needs no kernel of its own.

    Parameters:
        dtype: The data type of the matrix elements.

    Args:
        a: The matrix or view to negate.

    Returns:
        A boolean matrix of the same shape as `a`.
    """
    return _scalar_elementwise_view[out=DType.bool, func=Scalar[dtype].__eq__](
        a, Scalar[dtype](0)
    )


# ===---------------------------------------------------------------------- ===#
# Boolean reductions
# ===---------------------------------------------------------------------- ===#
# `all` and `any` accept any dtype, not just `DType.bool`, and test each
# element against zero the way NumPy and Python do. That matters because the
# comparisons above produce `Matrix[Scalar[DType.bool]]` but the operand is just as
# often a numeric matrix straight from arithmetic.
#
# They are written as direct walks rather than through `fold`, because a fold
# threads a `Scalar[dtype]` accumulator and the accumulator here is a `Bool` -
# a different type from the elements. Both short-circuit, which a fold could
# not do either.


def _holds[
    dtype: DType, //, *, zero: Bool
](a: MatrixView[Scalar[dtype], _]) -> Bool:
    """Returns whether an element of the view is zero, or is not zero."""
    var by_rows = a.is_row_contiguous()
    if not by_rows and not a.is_col_contiguous():
        for i in range(a.nrows()):
            for j in range(a.ncols()):
                if (a[i, j] == 0) == zero:
                    return True
        return False
    comptime w = 64 // size_of[Scalar[dtype]]()
    var length = a.ncols() if by_rows else a.nrows()
    var stride = a.row_stride() if by_rows else a.col_stride()
    for lane in range(a.nrows() if by_rows else a.ncols()):
        var ptr = a._data.unsafe_ptr().unsafe_offset(a.offset() + lane * stride)
        var k = 0
        while k + w <= length:
            var is_zero = ptr.unsafe_load[width=w](k).eq(0)
            comptime if zero:
                if is_zero.reduce_or():
                    return True
            else:
                if not is_zero.reduce_and():
                    return True
            k += w
        while k < length:
            if (ptr.unsafe_load(k) == 0) == zero:
                return True
            k += 1
    return False


def all[
    dtype: DType, origin: Origin[mut=False], //
](a: MatrixView[Scalar[dtype], origin]) -> Bool:
    """Returns True if every element is non-zero.

    True for an empty operand, as in NumPy and Python: there is no element
    that fails the test.

    Parameters:
        dtype: The data type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to test.

    Returns:
        True if no element equals zero.
    """
    return not _holds[zero=True](a)


def all[
    dtype: DType, origin: Origin[mut=False], //
](a: MatrixView[Scalar[dtype], origin], axis: Int) raises -> Matrix[
    Scalar[DType.bool]
]:
    """Returns, per lane, whether every element is non-zero.

    Parameters:
        dtype: The data type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to test.
        axis: The dimension to remove. 0 returns `1 x ncols`, 1 returns
            `nrows x 1`.

    Returns:
        A boolean matrix with one entry per lane.

    Raises:
        ValueError: If `axis` is neither 0 nor 1.
    """
    check_axis(axis, "all(a, axis)")
    var values = List[Scalar[DType.bool]](capacity=lane_count(a, axis))
    for k in range(lane_count(a, axis)):
        values.append(all(lane_view(a, axis, k)))
    return lanes_to_matrix(values^, axis)


def any[
    dtype: DType, origin: Origin[mut=False], //
](a: MatrixView[Scalar[dtype], origin]) -> Bool:
    """Returns True if at least one element is non-zero.

    False for an empty operand, as in NumPy and Python.

    Parameters:
        dtype: The data type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to test.

    Returns:
        True if any element differs from zero.
    """
    return _holds[zero=False](a)


def any[
    dtype: DType, origin: Origin[mut=False], //
](a: MatrixView[Scalar[dtype], origin], axis: Int) raises -> Matrix[
    Scalar[DType.bool]
]:
    """Returns, per lane, whether at least one element is non-zero.

    Parameters:
        dtype: The data type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to test.
        axis: The dimension to remove. 0 returns `1 x ncols`, 1 returns
            `nrows x 1`.

    Returns:
        A boolean matrix with one entry per lane.

    Raises:
        ValueError: If `axis` is neither 0 nor 1.
    """
    check_axis(axis, "any(a, axis)")
    var values = List[Scalar[DType.bool]](capacity=lane_count(a, axis))
    for k in range(lane_count(a, axis)):
        values.append(any(lane_view(a, axis, k)))
    return lanes_to_matrix(values^, axis)
