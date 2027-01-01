"""
Defines reductions that aggregate a matrix: sums, running sums, and the moments
`mean`, `variance` and `stddev`, with `cov` and `corrcoef` across variables.

Each routine comes in two arities. `sum(m)` reduces the whole matrix to one
scalar; `sum(m, axis)` reduces one dimension away and returns a matrix. Both
run through `routines/functional.mojo`, so the axis form is the full form
applied lane by lane rather than a second implementation of the same idea.

`axis` follows NumPy: it names the dimension that disappears. `sum(m, axis=0)`
adds down the columns and returns a `1 x ncols` result; `sum(m, axis=1)` adds
across the rows and returns `nrows x 1`. The result keeps two dimensions in
both cases, as NumPy's `keepdims=True` would - this library has no 1-D type to
degrade to, and a `1 x n` result composes with everything else here.
"""

from std.math import isfinite, sqrt

from decimo import BigInt, Numeric, Rootable

from linamo.errors import ValueError
from linamo.routines.functional import (
    accumulator_dtype,
    check_axis,
    fold_axis,
    fold_simd,
    lane_count,
    lane_view,
    lanes_to_matrix,
    sum_squares,
)
from linamo.routines.linalg import _power_of_two_below
from linamo.traits.conjugable import Conjugable
from linamo.types.complex import Complex
from linamo.types.matrix import Matrix
from linamo.types.matrix_view import MatrixView
from linamo.utils.kernels import at, dot


def _add_op[
    dtype: DType, w: Int
](a: SIMD[dtype, w], b: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return a + b


comptime _NO_MASK = (
    "`sum` does not take a mask. To count the true elements, write"
    " `la.sum(mask.astype[Int64]())`."
)


def _sum_wide[
    dtype: DType, //, acc_dtype: DType
](a: MatrixView[Scalar[dtype], _]) -> Scalar[acc_dtype]:
    """Sums every element in a dtype of its own."""
    return fold_simd[func=_add_op[acc_dtype, ...]](a, Scalar[acc_dtype](0))


def sum[
    dtype: DType, origin: Origin[mut=False], //
](a: MatrixView[Scalar[dtype], origin]) -> Scalar[dtype]:
    """Sums every element of a matrix or view.

    Parameters:
        dtype: The data type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to sum.

    Returns:
        The sum of all elements, or zero if the operand is empty.
    """
    comptime assert dtype != DType.bool, _NO_MASK
    return _sum_wide[accumulator_dtype[dtype]()](a).cast[dtype]()


def sum[
    T: Numeric, origin: Origin[mut=False], //
](a: MatrixView[T, origin]) raises -> T:
    """Sums every element of a matrix or view.

    The overload for exact and complex elements, one addition at a time.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to reduce.

    Returns:
        The sum of every element, or zero for an empty input.
    """
    # A narrow complex sum is added up in float64, as a narrow real one is.
    comptime if T == Complex[DType.float32]:
        return rebind[T](
            _sum_complex(rebind[MatrixView[Complex[DType.float32], origin]](a))
        ).copy()
    elif T == Complex[DType.float16]:
        return rebind[T](
            _sum_complex(rebind[MatrixView[Complex[DType.float16], origin]](a))
        ).copy()
    else:
        var acc = T.zero()
        for i in range(a.nrows()):
            for j in range(a.ncols()):
                acc = acc + a[i, j]
        return acc^


def _cast_complex[
    d: DType, //, to: DType
](a: MatrixView[Complex[d], _]) -> Matrix[Complex[to]]:
    """Converts the real and imaginary parts to another dtype."""
    var data = List[Complex[to]](capacity=a.size())
    for i in range(a.nrows()):
        for j in range(a.ncols()):
            ref z = a[i, j]
            data.append(Complex[to](z.re().cast[to](), z.im().cast[to]()))
    return Matrix(data^, a.nrows(), a.ncols())


def _sum_complex[d: DType, //](a: MatrixView[Complex[d], _]) -> Complex[d]:
    var re = Float64(0)
    var im = Float64(0)
    for i in range(a.nrows()):
        for j in range(a.ncols()):
            re += Float64(a[i, j].re())
            im += Float64(a[i, j].im())
    return Complex[d](re.cast[d](), im.cast[d]())


def sum[
    dtype: DType, origin: Origin[mut=False], //
](a: MatrixView[Scalar[dtype], origin], axis: Int) raises -> Matrix[
    Scalar[dtype]
]:
    """Sums along one axis.

    Parameters:
        dtype: The data type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to sum.
        axis: The dimension to remove. 0 sums down the columns and returns a
            `1 x ncols` matrix; 1 sums across the rows and returns `nrows x 1`.

    Returns:
        A new matrix holding one sum per lane.

    Raises:
        ValueError: If `axis` is neither 0 nor 1.
    """
    comptime assert dtype != DType.bool, _NO_MASK
    check_axis(axis, "sum()")
    comptime wide = accumulator_dtype[dtype]()
    return lanes_to_matrix[dtype](
        fold_axis[func=_add_op[wide, ...]](a, axis, Scalar[wide](0)), axis
    )


def sum[
    T: Numeric, origin: Origin[mut=False], //
](a: MatrixView[T, origin], axis: Int) raises -> Matrix[T]:
    """Sums an exact or complex matrix along one axis.

    Args:
        a: The matrix or view to sum.
        axis: The dimension reduced away: 0 for one sum per column, 1 for one
            per row.

    Returns:
        A `1 x ncols` matrix for axis 0, `nrows x 1` for axis 1.

    Raises:
        ValueError: If `axis` is not 0 or 1.
    """
    check_axis(axis, "sum()")
    var sums = List[T]()
    for k in range(lane_count(a, axis)):
        sums.append(sum(lane_view(a, axis, k)))
    return lanes_to_matrix(sums^, axis)


# ===----------------------------------------------------------------------===#
# Running sums
# ===----------------------------------------------------------------------===#
# A scan is not a fold: it produces one output per input rather than one per
# lane, so it does not go through `apply_along_axis`.


def cumsum[
    dtype: DType, origin: Origin[mut=False], //
](a: MatrixView[Scalar[dtype], origin]) raises Never -> Matrix[Scalar[dtype]]:
    """Returns the running sum over every element, in row-major order.

    Mirrors NumPy's `cumsum` with no axis: the matrix is read as if flattened
    C-contiguously, and the result has the same shape as the input rather than
    being flattened, so it can be read back with the original indices.

    Parameters:
        dtype: The data type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to scan.

    Returns:
        A new C-contiguous matrix of running sums.
    """
    var result = Matrix[Scalar[dtype]](a.nrows(), a.ncols(), a.ncols(), 1)
    var accumulation = Scalar[dtype](0)
    var k = 0
    for i in range(a.nrows()):
        for j in range(a.ncols()):
            accumulation += a[i, j]
            result._data[k] = accumulation
            k += 1
    return result^


def cumsum[
    dtype: DType, origin: Origin[mut=False], //
](a: MatrixView[Scalar[dtype], origin], axis: Int) raises -> Matrix[
    Scalar[dtype]
]:
    """Returns the running sum along one axis.

    Parameters:
        dtype: The data type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to scan.
        axis: The dimension to accumulate along. 0 runs down each column,
            1 runs across each row.

    Returns:
        A new C-contiguous matrix with the same shape as the input.

    Raises:
        ValueError: If `axis` is neither 0 nor 1.
    """
    check_axis(axis, "cumsum()")

    var result = Matrix[Scalar[dtype]](a.nrows(), a.ncols(), a.ncols(), 1)

    if axis == 0:
        for j in range(a.ncols()):
            var accumulation = Scalar[dtype](0)
            for i in range(a.nrows()):
                accumulation += a[i, j]
                result._data[i * a.ncols() + j] = accumulation
    else:
        for i in range(a.nrows()):
            var accumulation = Scalar[dtype](0)
            for j in range(a.ncols()):
                accumulation += a[i, j]
                result._data[i * a.ncols() + j] = accumulation

    return result^


# ===----------------------------------------------------------------------===#
# Moments: mean, variance, stddev
# ===----------------------------------------------------------------------===#
# The kernels `_mean` and `_variance` reduce one view, which is the whole matrix
# or one lane of it.
#
# Element types. A floating-point scalar takes the `Scalar[dtype]` overloads.
# Any other `Numeric` element takes the generic ones, except `BInt`: its
# division truncates, so the mean of `[1, 2]` would come back as 1 with no
# error. It is refused at compile time, as is an integer dtype; `astype` turns
# an integer matrix into a floating-point one.
#
# Complex elements change one thing, and it is the same thing everywhere: the
# squared deviation is `(x - mu) * conj(x - mu)`, a real number, not
# `(x - mu)^2`, which is complex and can cancel. `_mul_conj` is the one place
# that asks whether the element conjugates.


def _check_float[dtype: DType]():
    comptime assert dtype.is_floating_point(), (
        "Statistics need a floating-point element type: an integer division"
        " truncates. Convert first, e.g. `a.astype[Float64]()`."
    )


def _check_divides[T: AnyType]():
    comptime assert not (T == BigInt), (
        "Statistics are not defined over `BInt`: its division truncates, so a"
        " mean would be silently wrong. Build the matrix over `Decimal` or a"
        " floating-point type instead."
    )


def _check_dof(function: String, n: Int, ddof: Int) raises:
    if n - ddof <= 0:
        raise ValueError(
            function=function,
            message=(
                "Not enough observations: "
                + String(n)
                + " with ddof="
                + String(ddof)
                + " leaves no degrees of freedom."
            ),
        )


def _from_count[T: Numeric](n: Int) raises -> T:
    """Returns `n` as an element, since `Numeric` has no conversion from `Int`.

    Binary doubling, so this costs `O(log n)` additions rather than `n`.
    """
    var result = T.zero()
    var power = T.one()
    var k = n
    while k > 0:
        if k & 1:
            result = result + power
        power = power + power
        k >>= 1
    return result^


def _mul_conj[T: Numeric](a: T, b: T) raises -> T:
    """Returns `a * conj(b)`, which is `a * b` for a real element."""
    comptime if conforms_to(T, Conjugable):
        return a * b.conj()
    else:
        return a * b


def _count(v: MatrixView) raises -> Int:
    """Returns the number of elements to average, which may not be zero."""
    if v.size() == 0:
        raise ValueError(
            function="mean()",
            message="Cannot take the mean of an empty matrix.",
        )
    return v.size()


def _mean[dtype: DType, //](v: MatrixView[Scalar[dtype], _]) raises -> Float64:
    return _sum_wide[DType.float64](v) / Float64(_count(v))


def _mean[T: Numeric, //](v: MatrixView[T, _]) raises -> T:
    # Neither the sum nor the count need fit in a narrow type.
    comptime for d in [DType.float16, DType.float32]:
        comptime if T == Complex[d]:
            var wide = _cast_complex[DType.float64](
                rebind[MatrixView[Complex[d], v.origin]](v)
            )
            var m = _mean(wide.view())
            return rebind[T](
                Complex[d](m.re().cast[d](), m.im().cast[d]())
            ).copy()
    return sum(v.as_imm()) / _from_count[T](_count(v))


def _variance[
    dtype: DType, //
](
    v: MatrixView[Scalar[dtype], _], ddof: Int, function: String = "variance()"
) raises -> Float64:
    _check_dof(function, v.size(), ddof)
    return sum_squares(v, _mean(v)) / Float64(v.size() - ddof)


def _variance[
    T: Numeric, //
](v: MatrixView[T, _], ddof: Int, function: String = "variance()") raises -> T:
    _check_dof(function, v.size(), ddof)
    comptime for d in [DType.float16, DType.float32]:
        comptime if T == Complex[d]:
            var wide = _cast_complex[DType.float64](
                rebind[MatrixView[Complex[d], v.origin]](v)
            )
            var s = _variance(wide.view(), ddof)
            return rebind[T](Complex[d](s.re().cast[d]())).copy()
    var mu = _mean(v)
    var squares = List[T](capacity=v.size())
    for i in range(v.nrows()):
        for j in range(v.ncols()):
            var dev = v[i, j] - mu
            squares.append(_mul_conj(dev, dev))
    return sum(lanes_to_matrix(squares^, 0)) / _from_count[T](v.size() - ddof)


def _stddev[
    dtype: DType, //
](v: MatrixView[Scalar[dtype], _], ddof: Int) raises -> Scalar[dtype]:
    return Scalar[dtype](sqrt(_variance(v, ddof, "stddev()")))


def _stddev[
    T: Numeric & Rootable, //
](v: MatrixView[T, _], ddof: Int) raises -> T:
    # The root is taken before rounding, as the variance can leave the range.
    comptime for d in [DType.float16, DType.float32]:
        comptime if T == Complex[d]:
            var wide = _cast_complex[DType.float64](
                rebind[MatrixView[Complex[d], v.origin]](v)
            )
            var s = _stddev(wide.view(), ddof)
            return rebind[T](Complex[d](s.re().cast[d]())).copy()
    return _variance(v, ddof, "stddev()").sqrt()


# --- mean ---------------------------------------------------------------------


def mean[
    dtype: DType, origin: Origin[mut=False], //
](a: MatrixView[Scalar[dtype], origin]) raises -> Scalar[dtype]:
    """Returns the arithmetic mean of every element.

    Parameters:
        dtype: The data type of the matrix elements. Must be floating-point.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to average.

    Returns:
        The mean of all elements.

    Raises:
        ValueError: If the operand is empty.
    """
    _check_float[dtype]()
    return Scalar[dtype](_mean(a))


def mean[
    dtype: DType, origin: Origin[mut=False], //
](a: MatrixView[Scalar[dtype], origin], axis: Int) raises -> Matrix[
    Scalar[dtype]
]:
    """Returns the mean along one axis.

    Parameters:
        dtype: The data type of the matrix elements. Must be floating-point.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to average.
        axis: The dimension to remove. 0 averages down the columns and returns
            a `1 x ncols` matrix; 1 averages across the rows and returns
            `nrows x 1`.

    Returns:
        A new matrix holding one mean per lane.

    Raises:
        ValueError: If `axis` is neither 0 nor 1, or a lane is empty.
    """
    _check_float[dtype]()
    check_axis(axis, "mean()")
    var n = a.size() // max(lane_count(a, axis), 1)
    var means = fold_axis[func=_add_op[DType.float64, ...]](a, axis, Float64(0))
    if n == 0 and len(means) > 0:
        raise ValueError(
            function="mean()",
            message="Cannot take the mean of an empty matrix.",
        )
    for i in range(len(means)):
        means[i] /= Float64(n)
    return lanes_to_matrix[dtype](means^, axis)


def mean[
    T: Numeric, origin: Origin[mut=False], //
](a: MatrixView[T, origin]) raises -> T:
    """Returns the arithmetic mean of every element.

    The `Numeric` twin of the routine above, for `Decimal`, `Dec128` and the
    complex types. `BInt` is refused at compile time.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to average.

    Returns:
        The mean of all elements.

    Raises:
        ValueError: If the operand is empty.
    """
    _check_divides[T]()
    return _mean(a)


def mean[
    T: Numeric, origin: Origin[mut=False], //
](a: MatrixView[T, origin], axis: Int) raises -> Matrix[T]:
    """Returns the mean along one axis.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to average.
        axis: The dimension to remove, as in `sum(a, axis)`.

    Returns:
        A new matrix holding one mean per lane.

    Raises:
        ValueError: If `axis` is neither 0 nor 1, or a lane is empty.
    """
    _check_divides[T]()
    check_axis(axis, "mean()")
    var data = List[T](capacity=lane_count(a, axis))
    for k in range(lane_count(a, axis)):
        data.append(_mean(lane_view(a, axis, k)))
    return lanes_to_matrix(data^, axis)


# --- variance -----------------------------------------------------------------
# NumPy's `var`. `var` is a keyword in Mojo, so the routine takes the long name.


def variance[
    dtype: DType, origin: Origin[mut=False], //
](a: MatrixView[Scalar[dtype], origin], *, ddof: Int = 0) raises -> Scalar[
    dtype
]:
    """Returns the variance of every element: `sum((x - mean)^2) / (n - ddof)`.

    `ddof=0`, the default, is the population variance, as in NumPy; pass
    `ddof=1` for the unbiased sample variance.

    Parameters:
        dtype: The data type of the matrix elements. Must be floating-point.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to reduce.
        ddof: Delta degrees of freedom, subtracted from the element count.

    Returns:
        The variance of all elements.

    Raises:
        ValueError: If `n - ddof` is not positive.
    """
    _check_float[dtype]()
    return Scalar[dtype](_variance(a, ddof))


def variance[
    dtype: DType, origin: Origin[mut=False], //
](
    a: MatrixView[Scalar[dtype], origin], axis: Int, *, ddof: Int = 0
) raises -> Matrix[Scalar[dtype]]:
    """Returns the variance along one axis.

    Parameters:
        dtype: The data type of the matrix elements. Must be floating-point.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to reduce.
        axis: The dimension to remove, as in `sum(a, axis)`.
        ddof: Delta degrees of freedom, subtracted from the lane length.

    Returns:
        A new matrix holding one variance per lane.

    Raises:
        ValueError: If `axis` is neither 0 nor 1, or `n - ddof` is not
            positive.
    """
    _check_float[dtype]()
    check_axis(axis, "variance()")
    var data = List[Scalar[dtype]](capacity=lane_count(a, axis))
    for k in range(lane_count(a, axis)):
        data.append(Scalar[dtype](_variance(lane_view(a, axis, k), ddof)))
    return lanes_to_matrix(data^, axis)


def variance[
    T: Numeric, origin: Origin[mut=False], //
](a: MatrixView[T, origin], *, ddof: Int = 0) raises -> T:
    """Returns the variance of every element.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to reduce.
        ddof: Delta degrees of freedom, subtracted from the element count.

    Returns:
        The variance of all elements.

    Raises:
        ValueError: If `n - ddof` is not positive.
    """
    _check_divides[T]()
    return _variance(a, ddof)


def variance[
    T: Numeric, origin: Origin[mut=False], //
](a: MatrixView[T, origin], axis: Int, *, ddof: Int = 0) raises -> Matrix[T]:
    """Returns the variance along one axis.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to reduce.
        axis: The dimension to remove, as in `sum(a, axis)`.
        ddof: Delta degrees of freedom, subtracted from the lane length.

    Returns:
        A new matrix holding one variance per lane.

    Raises:
        ValueError: If `axis` is neither 0 nor 1, or `n - ddof` is not
            positive.
    """
    _check_divides[T]()
    check_axis(axis, "variance()")
    var data = List[T](capacity=lane_count(a, axis))
    for k in range(lane_count(a, axis)):
        data.append(_variance(lane_view(a, axis, k), ddof))
    return lanes_to_matrix(data^, axis)


# --- stddev -------------------------------------------------------------------
# NumPy's `std`. `std` is the root of the Mojo standard library and cannot be
# redefined, so the routine takes the long name, as `variance` does.


def stddev[
    dtype: DType, origin: Origin[mut=False], //
](a: MatrixView[Scalar[dtype], origin], *, ddof: Int = 0) raises -> Scalar[
    dtype
]:
    """Returns the standard deviation of every element, `sqrt(variance)`.

    Parameters:
        dtype: The data type of the matrix elements. Must be floating-point.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to reduce.
        ddof: Delta degrees of freedom, as in `variance`.

    Returns:
        The standard deviation of all elements.

    Raises:
        ValueError: If `n - ddof` is not positive.
    """
    _check_float[dtype]()
    return _stddev(a, ddof)


def stddev[
    dtype: DType, origin: Origin[mut=False], //
](
    a: MatrixView[Scalar[dtype], origin], axis: Int, *, ddof: Int = 0
) raises -> Matrix[Scalar[dtype]]:
    """Returns the standard deviation along one axis.

    Parameters:
        dtype: The data type of the matrix elements. Must be floating-point.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to reduce.
        axis: The dimension to remove, as in `sum(a, axis)`.
        ddof: Delta degrees of freedom, as in `variance`.

    Returns:
        A new matrix holding one standard deviation per lane.

    Raises:
        ValueError: If `axis` is neither 0 nor 1, or `n - ddof` is not
            positive.
    """
    _check_float[dtype]()
    check_axis(axis, "stddev()")
    var data = List[Scalar[dtype]](capacity=lane_count(a, axis))
    for k in range(lane_count(a, axis)):
        data.append(_stddev(lane_view(a, axis, k), ddof))
    return lanes_to_matrix(data^, axis)


def stddev[
    T: Numeric & Rootable, origin: Origin[mut=False], //
](a: MatrixView[T, origin], *, ddof: Int = 0) raises -> T:
    """Returns the standard deviation of every element.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to reduce.
        ddof: Delta degrees of freedom, as in `variance`.

    Returns:
        The standard deviation of all elements.

    Raises:
        ValueError: If `n - ddof` is not positive.
    """
    _check_divides[T]()
    return _stddev(a, ddof)


def stddev[
    T: Numeric & Rootable, origin: Origin[mut=False], //
](a: MatrixView[T, origin], axis: Int, *, ddof: Int = 0) raises -> Matrix[T]:
    """Returns the standard deviation along one axis.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to reduce.
        axis: The dimension to remove, as in `sum(a, axis)`.
        ddof: Delta degrees of freedom, as in `variance`.

    Returns:
        A new matrix holding one standard deviation per lane.

    Raises:
        ValueError: If `axis` is neither 0 nor 1, or `n - ddof` is not
            positive.
    """
    _check_divides[T]()
    check_axis(axis, "stddev()")
    var data = List[T](capacity=lane_count(a, axis))
    for k in range(lane_count(a, axis)):
        data.append(_stddev(lane_view(a, axis, k), ddof))
    return lanes_to_matrix(data^, axis)


# ===----------------------------------------------------------------------===#
# Covariance and correlation
# ===----------------------------------------------------------------------===#
# The variables are the *columns* by default: an `n_obs x n_vars` data matrix
# gives an `n_vars x n_vars` result, as in R, pandas and statsmodels. NumPy's
# default is the other way round, so `rowvar=True` is there for that layout.
#
# `cov` defaults to `ddof=1`, the unbiased sample covariance, where `variance`
# defaults to `ddof=0`. Both defaults are NumPy's. `corrcoef` takes no `ddof`:
# it cancels.
#
# Entry `[i, j]` is `sum_k (x_ki - mu_i) * conj(x_kj - mu_j) / (n - ddof)`, so
# the result is symmetric for a real element and Hermitian for a complex one.


def cov[
    dtype: DType, origin: Origin[mut=False], //
](
    a: MatrixView[Scalar[dtype], origin], *, rowvar: Bool = False, ddof: Int = 1
) raises -> Matrix[Scalar[dtype]]:
    """Returns the covariance matrix of the variables in `a`.

    Parameters:
        dtype: The data type of the matrix elements. Must be floating-point.
        origin: The origin of the operand.

    Args:
        a: The data. Each column is a variable and each row an observation,
            unless `rowvar` is set.
        rowvar: If True, each row is a variable instead, as in NumPy's default.
        ddof: Delta degrees of freedom. The default 1 gives the unbiased
            sample covariance; 0 gives the population one.

    Returns:
        A new `p x p` symmetric matrix, `p` the number of variables.

    Raises:
        ValueError: If the number of observations minus `ddof` is not
            positive.
    """
    _check_float[dtype]()
    # One variable per row, each centred on its mean.
    var x = a.to_matrix() if rowvar else a.transpose()
    var p = x.nrows()
    var n = x.ncols()
    _check_dof("cov()", n, ddof)
    var c = List[Float64](capacity=p * n)
    for i in range(p):
        var mu = _mean(x[i, :])
        for k in range(n):
            c.append(Float64(x[i, k]) - mu)

    # Symmetric, so each off-diagonal pair is computed once.
    var denom = Float64(n - ddof)
    var data = List[Scalar[dtype]](length=p * p, fill=0)
    for i in range(p):
        for j in range(i, p):
            var total = dot(at(c, i * n), at(c, j * n), n)
            data[i * p + j] = Scalar[dtype](total / denom)
            data[j * p + i] = data[i * p + j]
    return Matrix[Scalar[dtype]](data^, p, p)


def cov[
    T: Numeric, origin: Origin[mut=False], //
](
    a: MatrixView[T, origin], *, rowvar: Bool = False, ddof: Int = 1
) raises -> Matrix[T]:
    """Returns the covariance matrix of the variables in `a`.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The data, one variable per column unless `rowvar` is set.
        rowvar: If True, each row is a variable instead.
        ddof: Delta degrees of freedom; 1 by default.

    Returns:
        A new `p x p` symmetric matrix, `p` the number of variables.

    Raises:
        ValueError: If the number of observations minus `ddof` is not
            positive.
    """
    # A narrow complex matrix is worked out in float64, as a narrow real one is.
    comptime for d in [DType.float16, DType.float32]:
        comptime if T == Complex[d]:
            var wide = _cast_complex[DType.float64](
                rebind[MatrixView[Complex[d], origin]](a)
            )
            return rebind_var[Matrix[T]](
                _cast_complex[d](_cov(wide, rowvar=rowvar, ddof=ddof))
            )
    return _cov(a, rowvar=rowvar, ddof=ddof)


def _cov[
    T: Numeric, //
](a: MatrixView[T, _], *, rowvar: Bool, ddof: Int) raises -> Matrix[T]:
    _check_divides[T]()
    var x = a.to_matrix() if rowvar else a.transpose()
    var p = x.nrows()
    var n = x.ncols()
    _check_dof("cov()", n, ddof)
    for i in range(p):
        var mu = _mean(x[i, :])
        for k in range(n):
            x[i, k] = x[i, k] - mu
    var denom = _from_count[T](n - ddof)
    var data = List[T](capacity=p * p)
    for i in range(p):
        for j in range(p):
            var acc = T.zero()
            for k in range(n):
                acc = acc + _mul_conj(x[i, k], x[j, k])
            data.append(acc / denom)
    return Matrix[T](data^, p, p)


# TODO: consider adding Spearman correlation matrix
def corrcoef[
    dtype: DType, origin: Origin[mut=False], //
](
    a: MatrixView[Scalar[dtype], origin], *, rowvar: Bool = False
) raises -> Matrix[Scalar[dtype]]:
    """Returns the Pearson correlation matrix of the variables in `a`.

    Entry `[i, j]` is `cov[i, j] / sqrt(cov[i, i] * cov[j, j])`, clipped to
    `[-1, 1]` against rounding as NumPy does. A variable with zero variance
    gives NaN in its row and column.

    Parameters:
        dtype: The data type of the matrix elements. Must be floating-point.
        origin: The origin of the operand.

    Args:
        a: The data, one variable per column unless `rowvar` is set.
        rowvar: If True, each row is a variable instead.

    Returns:
        A new `p x p` symmetric matrix with ones on the diagonal.

    Raises:
        ValueError: If there are fewer than two observations.
    """
    _check_float[dtype]()
    # A covariance can leave the range of the type. A correlation cannot, and it
    # does not depend on the scale of a variable.
    var x = a.astype[Float64]()
    if not rowvar:
        x = x.transpose()
    for var row in x.rows_mut():
        var largest = Float64(0)
        for k in range(row.ncols()):
            largest = max(largest, abs(row[0, k]))
        if isfinite(largest):
            row /= _power_of_two_below(largest)
    var c = cov(x, rowvar=True, ddof=1)
    var p = c.nrows()
    var sd = List[Float64](capacity=p)
    for i in range(p):
        sd.append(sqrt(c[i, i]))
    var data = List[Scalar[dtype]](capacity=p * p)
    for i in range(p):
        for j in range(p):
            var r = c[i, j] / sd[i] / sd[j]
            if r > 1:
                r = 1
            elif r < -1:
                r = -1
            data.append(Scalar[dtype](r))
    return Matrix[Scalar[dtype]](data^, p, p)


def corrcoef[
    T: Numeric & Rootable, origin: Origin[mut=False], //
](a: MatrixView[T, origin], *, rowvar: Bool = False) raises -> Matrix[T]:
    """Returns the Pearson correlation matrix of the variables in `a`.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The data, one variable per column unless `rowvar` is set.
        rowvar: If True, each row is a variable instead.

    Returns:
        A new `p x p` symmetric matrix with ones on the diagonal.

    Raises:
        ValueError: If there are fewer than two observations.
        ZeroDivisionError: If a variable has zero variance.
    """
    # A narrow complex matrix is worked out in float64, as a narrow real one is.
    comptime for d in [DType.float16, DType.float32]:
        comptime if T == Complex[d]:
            var wide = _cast_complex[DType.float64](
                rebind[MatrixView[Complex[d], origin]](a)
            )
            return rebind_var[Matrix[T]](
                _cast_complex[d](_corrcoef(wide, rowvar=rowvar))
            )
    return _corrcoef(a, rowvar=rowvar)


def _corrcoef[
    T: Numeric & Rootable, //
](a: MatrixView[T, _], *, rowvar: Bool) raises -> Matrix[T]:
    _check_divides[T]()
    var x = a.to_matrix() if rowvar else a.transpose()
    comptime if T == Complex[DType.float64]:
        # As for real elements: each variable is scaled into range.
        for row in x.rows_mut():
            var largest = Float64(0)
            for k in range(row.ncols()):
                ref z = rebind[Complex[DType.float64]](row[0, k])
                largest = max(largest, max(abs(z.re()), abs(z.im())))
            if isfinite(largest) and largest > 0:
                var scale = rebind[T](
                    Complex[DType.float64](_power_of_two_below(largest))
                ).copy()
                for k in range(row.ncols()):
                    row[0, k] = row[0, k] / scale
    var c = _cov(x, rowvar=True, ddof=1)
    var p = c.nrows()
    var sd = List[T](capacity=p)
    for i in range(p):
        sd.append(c[i, i].sqrt())
    var data = List[T](capacity=p * p)
    for i in range(p):
        for j in range(p):
            data.append(c[i, j] / sd[i] / sd[j])
    return Matrix[T](data^, p, p)
