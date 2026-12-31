"""
Defines linear algebra routines for matrices.
"""

from std.math import inf, isfinite, sqrt
from std.utils.numerics import FPUtils, max_finite

from decimo import BigInt, Numeric, Rootable

from linamo.errors import ValueError
import linamo.routines.math

from linamo.routines.functional import accumulator_dtype
from linamo.traits.conjugable import Conjugable
from linamo.types.complex import Complex
from linamo.types.matrix import Matrix
from linamo.types.matrix_view import MatrixView
from linamo.utils.indexing import get_offset

# ===---------------------------------------------------------------------- ===#
# Transpose
# ===---------------------------------------------------------------------- ===#


def transpose[
    T: Copyable & Deinitable, origin: Origin, //
](view: MatrixView[T, origin]) raises Never -> Matrix[T]:
    """Returns the transpose of a matrix view.

    The result is always stored in row-major (C) order regardless of the
    input layout.

    Transposing only moves elements, so this is generic over the element type
    and works for a `Matrix[BigInt]` as readily as a `Matrix[Float64]`. The
    loop walks the *result* in buffer order rather than scattering into
    uninitialised storage, which is what makes it safe for an element that
    owns a heap allocation.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the input view.

    Args:
        view: The matrix or view to transpose.

    Returns:
        A new C-contiguous matrix with the rows and columns exchanged.
    """
    var nrows = view.ncols()  # transposed
    var ncols = view.nrows()  # transposed
    var data = List[T](capacity=nrows * ncols)
    for i in range(nrows):
        for j in range(ncols):
            data.append(view[j, i].copy())
    return Matrix[T](
        buffer=data^,
        nrows=nrows,
        ncols=ncols,
        row_stride=ncols,
        col_stride=1,
    )


# [Mojo Miji]
# A function that does not raise builds its result directly in the variable that
# is assigned to. In `a = transpose(a)` that is `a`, whose elements the view
# argument borrows, and the compiler rejects the overlap. A `Matrix` argument
# has no origin in its type, so there the compiler makes a temporary. Hence this
# overload, and the ones of `conj_transpose`, `logical_not`, `scalar_logical_*`
# and `*_like`. A routine that raises does not need one.
# ===---------------------------------------------------------------------- ===#
# Conjugate transpose
# ===---------------------------------------------------------------------- ===#
# The transpose a complex algorithm actually wants. `A @ conj_transpose(A)` is
# the Hermitian form that plays the role `A @ transpose(A)` plays over the
# reals: its diagonal is a sum of squared magnitudes, hence real and
# non-negative, which is what makes a Cholesky factor exist. Plain `transpose`
# over complex elements gives a bilinear form instead, whose diagonal can be
# negative or complex, and every energy argument built on it fails.
#
# Conjugation is the identity on a real element, so this is offered for every
# element type rather than for complex alone: an algorithm written in terms of
# `conj_transpose` is then correct over both, and reads the same in the two
# places. The generic overload below is exactly `transpose`; only the complex
# one conjugates.


def conj_transpose[
    T: Copyable & Deinitable, origin: Origin, //
](view: MatrixView[T, origin]) raises Never -> Matrix[T] where not conforms_to(
    T, Conjugable
):
    """Returns the conjugate transpose of a matrix view.

    An element type with no conjugate of its own is its own conjugate, so this
    is the plain transpose. It exists so that an algorithm written in terms of
    `conj_transpose` stays correct over a real element type and reads the same
    in both places.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the input view.

    Args:
        view: The matrix or view to transpose.

    Returns:
        A new C-contiguous matrix with the rows and columns exchanged.
    """
    return transpose(view)


def conj_transpose[
    T: Conjugable, origin: Origin, //
](view: MatrixView[T, origin]) raises Never -> Matrix[T] where conforms_to(
    T, Conjugable
):
    """Returns the conjugate transpose of a matrix view.

    Element `[i, j]` of the result is the conjugate of element `[j, i]` of the
    input. Both steps happen in the one traversal, so this costs no more than
    a transpose.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the input view.

    Args:
        view: The matrix or view to transpose.

    Returns:
        A new C-contiguous matrix, transposed and conjugated.
    """
    var nrows = view.ncols()  # transposed
    var ncols = view.nrows()  # transposed
    var data = List[T](capacity=nrows * ncols)
    for i in range(nrows):
        for j in range(ncols):
            data.append(view[j, i].conj())
    return Matrix[T](
        buffer=data^,
        nrows=nrows,
        ncols=ncols,
        row_stride=ncols,
        col_stride=1,
    )


def trace[
    dtype: DType, origin: Origin, //
](view: MatrixView[Scalar[dtype], origin]) raises -> Scalar[dtype]:
    """Computes the trace (sum of diagonal elements) of a square matrix view."""
    if view.nrows() != view.ncols():
        raise ValueError(
            function="trace()",
            message="Matrix must be square to compute trace.",
        )
    var result: Scalar[dtype] = 0
    for i in range(view.nrows()):
        result += view[i, i]
    return result


def trace[
    T: Numeric, origin: Origin, //
](view: MatrixView[T, origin]) raises -> T:
    """Computes the trace (sum of diagonal elements) of a square matrix view.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the operand.

    Args:
        view: The matrix or view to reduce. Must be square.

    Raises:
        ValueError: If the matrix is not square.

    Returns:
        The sum of the diagonal elements.
    """
    if view.nrows() != view.ncols():
        raise ValueError(
            function="trace()",
            message="Matrix must be square to compute trace.",
        )
    var acc = T.zero()
    for i in range(view.nrows()):
        acc = acc + view[i, i]
    return acc^


def _check_divides[dtype: DType]():
    """Refuses an integer dtype in a routine that divides."""
    comptime assert dtype.is_floating_point(), (
        "This routine divides, and integer division truncates. Convert the"
        " matrix first, e.g. `a.astype[Float64]()`."
    )


def _check_divides[T: Numeric]():
    """Refuses `BigInt` in a routine that divides."""
    comptime assert T != BigInt, (
        "This routine divides, and `BigInt` division truncates. Use a"
        " `Decimal` matrix instead."
    )


def lu[
    dtype: DType, origin: Origin, //
](
    view: MatrixView[Scalar[dtype], origin],
) raises -> Tuple[
    Matrix[Scalar[dtype]], Matrix[Scalar[dtype]], List[Int]
]:
    """Computes the LU decomposition with partial pivoting: PA = LU.

    The input matrix view is decomposed into a unit lower-triangular matrix L,
    an upper-triangular matrix U, and a permutation vector P such that
    the rows of A permuted by P equal L @ U.

    P is a list of row indices, not a matrix: row `i` of PA is row `P[i]` of
    A. This differs from `scipy.linalg.lu`, which returns a permutation matrix
    and factors A = PLU. At each step the pivot is the entry of largest
    absolute value on or below the diagonal of the current column, and a tie
    keeps the upper row.

    A singular matrix decomposes without complaint and leaves a zero on the
    diagonal of U, which is what lets `det` report zero for it. The routines
    that go on to divide by that diagonal are the ones that raise.

    Parameters:
        dtype: The data type of the matrix elements.
        origin: The origin of the operand.

    Args:
        view: The square matrix or view to decompose.

    Returns:
        The triple `(L, U, P)`: L is unit lower-triangular, U is
        upper-triangular, both are new `n x n` matrices in row-major order,
        and P is the row permutation described above.

    Raises:
        ValueError: If the matrix is not square.
    """
    _check_divides[dtype]()
    if view.nrows() != view.ncols():
        raise ValueError(
            function="lu()",
            message="Matrix must be square for LU decomposition.",
        )
    var n = view.nrows()

    # Work on a row-major copy for uniform indexing.
    var u_data = List[Scalar[dtype]](unsafe_uninit_length=n * n)
    for i in range(n):
        for j in range(n):
            u_data[i * n + j] = view[i, j]

    var l_data = List[Scalar[dtype]](length=n * n, fill=0)

    # Initialise piv as identity permutation.
    var piv = List[Int](unsafe_uninit_length=n)
    for i in range(n):
        piv[i] = i

    for k in range(n):
        # --- partial pivoting: find row with largest |u[i,k]| for i >= k ---
        var max_val: Scalar[dtype] = 0
        var max_row = k
        for i in range(k, n):
            var val = u_data[i * n + k]
            if val < 0:
                val = -val
            if val > max_val or val != val:
                max_val = val
                max_row = i

        # Swap rows in u_data
        if max_row != k:
            for j in range(n):
                var tmp = u_data[k * n + j]
                u_data[k * n + j] = u_data[max_row * n + j]
                u_data[max_row * n + j] = tmp
            # Swap already-computed L columns
            for j in range(k):
                var tmp = l_data[k * n + j]
                l_data[k * n + j] = l_data[max_row * n + j]
                l_data[max_row * n + j] = tmp
            # Swap piv
            var tmp_piv = piv[k]
            piv[k] = piv[max_row]
            piv[max_row] = tmp_piv

        # --- elimination ---
        var pivot = u_data[k * n + k]
        if pivot == 0:
            # Every entry on or below the diagonal in this column is zero, so
            # there is no pivot and nothing to eliminate. Dividing anyway would
            # make each factor 0 / 0 = NaN and spread NaN through U. Skipping
            # leaves the zero on U's diagonal, which correctly marks the matrix
            # as singular.
            continue
        for i in range(k + 1, n):
            var factor = u_data[i * n + k] / pivot
            l_data[i * n + k] = factor
            for j in range(k, n):
                u_data[i * n + j] = (
                    u_data[i * n + j] - factor * u_data[k * n + j]
                )

    # Set L diagonal to 1.
    for i in range(n):
        l_data[i * n + i] = 1

    # Zero out below-diagonal in U.
    for i in range(n):
        for j in range(i):
            u_data[i * n + j] = 0

    var L = Matrix[Scalar[dtype]](
        buffer=l_data^, nrows=n, ncols=n, row_stride=n, col_stride=1
    )
    var U = Matrix[Scalar[dtype]](
        buffer=u_data^, nrows=n, ncols=n, row_stride=n, col_stride=1
    )
    return (L^, U^, piv^)


# ===---------------------------------------------------------------------- ===#
# Elimination over arbitrary-precision elements
# ===---------------------------------------------------------------------- ===#
# `lu`, `det`, `solve` and `inv` each carry a second implementation below the
# scalar one, reached when the element type is `decimo.Numeric`. The algorithm
# is the same in both; what differs is that there is no vector instruction to
# reach for, and the constants are `T.zero()` and `T.one()` rather than
# literals.
#
# Partial pivoting is the one step that needs more than `Numeric`: it has to
# rank candidate pivots by magnitude. That used to be spelled with
# `Comparable` in the bound and `-x if x < T.zero() else x` in the body, which
# reads as an ordering requirement but is really an `abs` requirement wearing
# an order's clothes. The distinction does not matter until an element type
# has a magnitude and no order --- which is exactly what a complex number is.
# There is no ordering on the complex plane, and any invented one would make
# `a < b` mean something no user of complex numbers expects.
#
# So the ranking is a parameter. `_larger_magnitude_ordered` recovers the old
# behaviour for element types that do have an order, and
# `_larger_magnitude_complex` ranks by `|re| + |im|`. Everything below is
# written once against that parameter, so the complex overloads are two-line
# functions rather than a third copy of elimination.
#
# These routines divide, and `BigInt` division truncates, so all but `det`
# refuse it at compile time. `det` over it takes Bareiss's elimination, where
# every division is exact.


def _larger_magnitude_ordered[
    T: Numeric & Comparable
](a: T, b: T) raises -> Bool:
    """Returns whether `|a| > |b|`, for an element type that has an order.

    Parameters:
        T: The element type.

    Args:
        a: The candidate pivot.
        b: The best pivot so far.

    Returns:
        True if `a` has the larger magnitude.
    """
    var abs_a = -a if a < T.zero() else a.copy()
    var abs_b = -b if b < T.zero() else b.copy()
    return abs_b < abs_a


def _larger_magnitude_complex[
    d: DType
](a: Complex[d], b: Complex[d]) raises -> Bool:
    """Returns whether `a` is the larger pivot, ranking by `|re| + |im|`.

    The sum is within a factor of `sqrt(2)` of the magnitude and needs neither a
    square root nor a square that could overflow. LAPACK ranks the same way.

    Parameters:
        d: The component dtype.

    Args:
        a: The candidate pivot.
        b: The best pivot so far.

    Returns:
        True if `a` has the larger magnitude.
    """
    var size_a = abs(a.re()) + abs(a.im())
    # A NaN wins, so that it reaches the result instead of being skipped.
    return size_a > abs(b.re()) + abs(b.im()) or size_a != size_a


def _lu_core[
    T: Numeric & Equatable,
    origin: Origin,
    //,
    larger: def(T, T) raises thin -> Bool,
](view: MatrixView[T, origin]) raises -> Tuple[Matrix[T], Matrix[T], List[Int]]:
    """Computes the LU decomposition with partial pivoting: PA = LU.

    The input matrix view is decomposed into a unit lower-triangular matrix L,
    an upper-triangular matrix U, and a permutation vector P such that the rows
    of A permuted by P equal L @ U.

    A singular matrix decomposes without complaint and leaves a zero on the
    diagonal of U, which is what lets `det` report zero for it. The routines
    that go on to divide by that diagonal are the ones that raise.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the operand.
        larger: Returns whether its first argument has the larger magnitude,
            used to choose the pivot.

    Args:
        view: The square matrix or view to decompose.

    Returns:
        The triple `(L, U, P)`.

    Raises:
        ValueError: If the matrix is not square.
    """
    _check_divides[T]()
    if view.nrows() != view.ncols():
        raise ValueError(
            function="lu()",
            message="Matrix must be square for LU decomposition.",
        )
    var n = view.nrows()
    var zero = T.zero()

    # Work on a row-major copy for uniform indexing.
    var u_data = List[T](length=n * n, fill=zero)
    for i in range(n):
        for j in range(n):
            u_data[i * n + j] = view[i, j].copy()

    var l_data = List[T](length=n * n, fill=zero)

    # Initialise piv as identity permutation.
    var piv = List[Int](unsafe_uninit_length=n)
    for i in range(n):
        piv[i] = i

    for k in range(n):
        # --- partial pivoting: find row with largest |u[i,k]| for i >= k ---
        # `larger` is what makes this routine serve an element type with no
        # order: it is handed the two candidates and answers which has the
        # greater magnitude, without the caller ever ranking `T` directly.
        var max_row = k
        for i in range(k + 1, n):
            if larger(u_data[i * n + k], u_data[max_row * n + k]):
                max_row = i

        # Swap rows in u_data
        if max_row != k:
            for j in range(n):
                var tmp = u_data[k * n + j].copy()
                u_data[k * n + j] = u_data[max_row * n + j].copy()
                u_data[max_row * n + j] = tmp^
            # Swap already-computed L columns
            for j in range(k):
                var tmp = l_data[k * n + j].copy()
                l_data[k * n + j] = l_data[max_row * n + j].copy()
                l_data[max_row * n + j] = tmp^
            # Swap piv
            var tmp_piv = piv[k]
            piv[k] = piv[max_row]
            piv[max_row] = tmp_piv

        # --- elimination ---
        var pivot = u_data[k * n + k].copy()
        if pivot == zero:
            # Nothing in this column to eliminate with. Dividing would raise,
            # and the zero left on U's diagonal is the honest result.
            continue
        for i in range(k + 1, n):
            var factor = u_data[i * n + k] / pivot
            for j in range(k, n):
                u_data[i * n + j] = (
                    u_data[i * n + j] - factor * u_data[k * n + j]
                )
            l_data[i * n + k] = factor^

    # Set L diagonal to 1.
    var one = T.one()
    for i in range(n):
        l_data[i * n + i] = one.copy()

    # Zero out below-diagonal in U.
    for i in range(n):
        for j in range(i):
            u_data[i * n + j] = zero.copy()

    var L = Matrix[T](
        buffer=l_data^, nrows=n, ncols=n, row_stride=n, col_stride=1
    )
    var U = Matrix[T](
        buffer=u_data^, nrows=n, ncols=n, row_stride=n, col_stride=1
    )
    return (L^, U^, piv^)


def lu[
    T: Numeric & Comparable, origin: Origin, //
](view: MatrixView[T, origin]) raises -> Tuple[Matrix[T], Matrix[T], List[Int]]:
    """Computes the LU decomposition with partial pivoting: PA = LU.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the operand.

    Args:
        view: The square matrix or view to decompose.

    Returns:
        The triple `(L, U, P)`.

    Raises:
        ValueError: If the matrix is not square.
    """
    return _lu_core[larger=_larger_magnitude_ordered[T]](view)


def lu[
    d: DType, origin: Origin, //
](view: MatrixView[Complex[d], origin]) raises -> Tuple[
    Matrix[Complex[d]], Matrix[Complex[d]], List[Int]
]:
    """Computes the LU decomposition of a complex matrix: PA = LU.

    Pivots on `|z|`, which is a real number and does order, rather than on the
    element itself, which does not.

    Parameters:
        d: The component dtype of the matrix elements.
        origin: The origin of the operand.

    Args:
        view: The square matrix or view to decompose.

    Returns:
        The triple `(L, U, P)`.

    Raises:
        ValueError: If the matrix is not square.
    """
    return _lu_core[larger=_larger_magnitude_complex[d]](view)


def cholesky[
    dtype: DType, origin: Origin, //
](view: MatrixView[Scalar[dtype], origin]) raises -> Matrix[Scalar[dtype]]:
    """Computes the Cholesky decomposition: A = L L^T.

    The input must be a symmetric positive-definite matrix view. The result is
    a lower-triangular matrix L such that A = L @ L^T.
    """
    _check_divides[dtype]()
    if view.nrows() != view.ncols():
        raise ValueError(
            function="cholesky()",
            message="Matrix must be square for Cholesky decomposition.",
        )
    var n = view.nrows()
    var l_data = List[Scalar[dtype]](length=n * n, fill=0)

    for i in range(n):
        for j in range(i + 1):
            var s: Scalar[dtype] = 0
            for k in range(j):
                s += l_data[i * n + k] * l_data[j * n + k]

            if i == j:
                var diag_val = view[i, i] - s
                if diag_val <= 0:
                    raise ValueError(
                        function="cholesky()",
                        message=(
                            "Matrix is not positive-definite (non-positive"
                            " diagonal encountered)."
                        ),
                    )
                l_data[i * n + j] = sqrt(diag_val)
            else:
                l_data[i * n + j] = (view[i, j] - s) / l_data[j * n + j]

    return Matrix[Scalar[dtype]](
        buffer=l_data^, nrows=n, ncols=n, row_stride=n, col_stride=1
    )


def cholesky[
    d: DType, origin: Origin, //
](view: MatrixView[Complex[d], origin]) raises -> Matrix[Complex[d]]:
    """Computes the Cholesky decomposition of a Hermitian matrix: A = L L^H.

    The input must be Hermitian positive-definite. The result is a lower
    triangular L with a real positive diagonal such that
    `L @ conj_transpose(L)` is A.

    Only the lower triangle is read, and only the real part of the diagonal,
    as the scalar overload reads only the lower triangle of a symmetric
    matrix. A Hermitian matrix has a real diagonal by definition, so the
    imaginary part there carries no information; ignoring it rather than
    checking it against a tolerance is what LAPACK's `zpotrf` does, and it
    avoids inventing a scale-dependent threshold.

    Parameters:
        d: The component dtype of the matrix elements.
        origin: The origin of the operand.

    Args:
        view: The Hermitian positive-definite matrix or view to factor.

    Returns:
        The lower triangular factor L.

    Raises:
        ValueError: If the matrix is not square, or not positive-definite.
    """
    if view.nrows() != view.ncols():
        raise ValueError(
            function="cholesky()",
            message="Matrix must be square for Cholesky decomposition.",
        )
    var n = view.nrows()
    var l_data = List[Complex[d]](length=n * n, fill=Complex[d].zero())

    for i in range(n):
        for j in range(i + 1):
            # [Mojo Miji]
            # The conjugate is on the second factor, so on the diagonal this
            # sum is a sum of squared magnitudes: real, and the reason the
            # diagonal of L comes out real.
            var s = Complex[d].zero()
            for k in range(j):
                s = s + l_data[i * n + k] * l_data[j * n + k].conj()

            if i == j:
                var diag = view[i, i] - s
                if diag.re() <= 0:
                    raise ValueError(
                        function="cholesky()",
                        message=(
                            "Matrix is not positive-definite (non-positive"
                            " diagonal encountered)."
                        ),
                    )
                l_data[i * n + j] = Complex[d](sqrt(diag.re()))
            else:
                l_data[i * n + j] = (view[i, j] - s) / l_data[j * n + j]

    return Matrix[Complex[d]](
        buffer=l_data^, nrows=n, ncols=n, row_stride=n, col_stride=1
    )


def qr[
    dtype: DType, origin: Origin, //
](view: MatrixView[Scalar[dtype], origin]) raises -> Tuple[
    Matrix[Scalar[dtype]], Matrix[Scalar[dtype]]
]:
    """Computes the QR decomposition: A = Q R (Householder reflections).

    Works for any m x n matrix view with m >= n.
    """
    _check_divides[dtype]()
    var m = view.nrows()
    var n = view.ncols()
    if m < n:
        raise ValueError(
            function="qr()",
            message="QR decomposition requires nrows >= ncols.",
        )

    # Copy A into row-major R workspace (m x n).
    var r_data = List[Scalar[dtype]](unsafe_uninit_length=m * n)
    for i in range(m):
        for j in range(n):
            r_data[i * n + j] = view[i, j]

    # Q starts as identity (m x m).
    var q_data = List[Scalar[dtype]](length=m * m, fill=0)
    for i in range(m):
        q_data[i * m + i] = 1

    for k in range(n):
        # --- Build Householder vector v for column k below row k ---
        # Compute norm of r_data[k:m, k].
        # The column is divided by its largest entry first, so that the squares
        # neither overflow nor underflow. The reflector does not depend on the
        # length of v.
        var largest: Scalar[dtype] = 0
        for i in range(k, m):
            var size = abs(r_data[i * n + k])
            if size > largest or size != size:
                largest = size
        if largest == 0:
            continue  # Column is already zero; skip.
        var sigma: Scalar[dtype] = 0
        for i in range(k, m):
            var x = r_data[i * n + k] / largest
            sigma += x * x
        var norm_x = sqrt(sigma)

        # Choose sign to avoid cancellation.
        var x_k = r_data[k * n + k] / largest
        var sign: Scalar[dtype] = 1
        if x_k < 0:
            sign = -1
        var v_k0 = x_k + sign * norm_x

        # Store v in a temporary list (length m - k). v[0] = v_k0, rest = r[i,k].
        var v_len = m - k
        var v = List[Scalar[dtype]](unsafe_uninit_length=v_len)
        v[0] = v_k0
        for i in range(1, v_len):
            v[i] = r_data[(k + i) * n + k] / largest

        # Compute tau = 2 / (v^T v).
        var vtv: Scalar[dtype] = 0
        for i in range(v_len):
            vtv += v[i] * v[i]
        var tau = Scalar[dtype](2) / vtv

        # --- Apply Householder to R: R[k:m, k:n] -= tau * v * (v^T * R[k:m, k:n]) ---
        for j in range(k, n):
            var dot: Scalar[dtype] = 0
            for i in range(v_len):
                dot += v[i] * r_data[(k + i) * n + j]
            for i in range(v_len):
                r_data[(k + i) * n + j] = (
                    r_data[(k + i) * n + j] - tau * v[i] * dot
                )
        for i in range(k + 1, m):
            r_data[i * n + k] = 0  # Zero by construction, up to rounding.

        # --- Accumulate Q: Q[:, k:m] -= tau * (Q[:, k:m] * v) * v^T ---
        for i in range(m):
            var dot: Scalar[dtype] = 0
            for j2 in range(v_len):
                dot += q_data[i * m + (k + j2)] * v[j2]
            for j2 in range(v_len):
                q_data[i * m + (k + j2)] = (
                    q_data[i * m + (k + j2)] - tau * dot * v[j2]
                )

    var Q = Matrix[Scalar[dtype]](
        buffer=q_data^, nrows=m, ncols=m, row_stride=m, col_stride=1
    )
    var R = Matrix[Scalar[dtype]](
        buffer=r_data^, nrows=m, ncols=n, row_stride=n, col_stride=1
    )
    return (Q^, R^)


def qr[
    d: DType, origin: Origin, //
](view: MatrixView[Complex[d], origin]) raises -> Tuple[
    Matrix[Complex[d]], Matrix[Complex[d]]
]:
    """Computes the QR decomposition of a complex matrix: A = Q R.

    Q is unitary --- `conj_transpose(Q) @ Q` is the identity, which is what
    "orthogonal" becomes over the complex field --- and R is upper triangular.
    Works for any m x n view with m >= n.

    Parameters:
        d: The component dtype of the matrix elements.
        origin: The origin of the operand.

    Args:
        view: The matrix or view to factor.

    Returns:
        The pair `(Q, R)`.

    Raises:
        ValueError: If the matrix has fewer rows than columns.
    """
    var m = view.nrows()
    var n = view.ncols()
    if m < n:
        raise ValueError(
            function="qr()",
            message="QR decomposition requires nrows >= ncols.",
        )

    var r_data = List[Complex[d]](length=m * n, fill=Complex[d].zero())
    for i in range(m):
        for j in range(n):
            r_data[i * n + j] = view[i, j].copy()

    var q_data = List[Complex[d]](length=m * m, fill=Complex[d].zero())
    for i in range(m):
        q_data[i * m + i] = Complex[d].one()

    for k in range(n):
        # --- Householder vector for column k below row k --------------- #
        # The magnitude of the column is a sum of squared magnitudes, so it
        # is real even though nothing else here is.
        var largest = Scalar[d](0)
        for i in range(k, m):
            var size = r_data[i * n + k].norm()
            if size > largest or size != size:
                largest = size
        if largest == 0:
            continue  # Column is already zero; skip.
        var sigma = Scalar[d](0)
        for i in range(k, m):
            sigma += (r_data[i * n + k] / Complex[d](largest)).squared_norm()
        var norm_x = sqrt(sigma)

        # [Mojo Miji]
        # Over the reals the reflector's sign is chosen to point away from
        # `x_k`, which is what keeps `v[0]` from cancelling. The complex
        # analogue of a sign is a phase: `x_k / |x_k|` is the unit number
        # pointing the same way as `x_k`, and `|v[0]|` then comes out as
        # `|x_k| + norm_x`, the largest it can be. A zero `x_k` has no
        # direction to preserve, so any unit number will do and one is the
        # cheapest.
        var x_k = r_data[k * n + k] / Complex[d](largest)
        var x_k_mag = x_k.norm()
        var phase = Complex[d].one()
        if x_k_mag != 0:
            phase = Complex[d](x_k.re() / x_k_mag, x_k.im() / x_k_mag)

        var v_len = m - k
        var v = List[Complex[d]](length=v_len, fill=Complex[d].zero())
        v[0] = x_k + phase * Complex[d](norm_x)
        for i in range(1, v_len):
            v[i] = r_data[(k + i) * n + k] / Complex[d](largest)

        # tau = 2 / (v^H v). The denominator is real for the same reason.
        var vhv = Scalar[d](0)
        for i in range(v_len):
            vhv += v[i].squared_norm()
        if vhv == 0:
            continue
        var tau = Complex[d](Scalar[d](2) / vhv)

        # --- R <- (I - tau v v^H) R ------------------------------------ #
        for j in range(k, n):
            var dot = Complex[d].zero()
            for i in range(v_len):
                dot = dot + v[i].conj() * r_data[(k + i) * n + j]
            for i in range(v_len):
                r_data[(k + i) * n + j] = (
                    r_data[(k + i) * n + j] - tau * v[i] * dot
                )
        for i in range(k + 1, m):
            r_data[i * n + k] = Complex[d].zero()

        # --- Q <- Q (I - tau v v^H) ------------------------------------ #
        for i in range(m):
            var dot = Complex[d].zero()
            for j2 in range(v_len):
                dot = dot + q_data[i * m + (k + j2)] * v[j2]
            for j2 in range(v_len):
                q_data[i * m + (k + j2)] = (
                    q_data[i * m + (k + j2)] - tau * dot * v[j2].conj()
                )

    var Q = Matrix[Complex[d]](
        buffer=q_data^, nrows=m, ncols=m, row_stride=m, col_stride=1
    )
    var R = Matrix[Complex[d]](
        buffer=r_data^, nrows=m, ncols=n, row_stride=n, col_stride=1
    )
    return (Q^, R^)


def det[
    dtype: DType, origin: Origin, //
](view: MatrixView[Scalar[dtype], origin]) raises -> Scalar[dtype]:
    """Computes the determinant of a square matrix view via LU decomposition."""
    if view.nrows() != view.ncols():
        raise ValueError(
            function="det()",
            message="Matrix must be square to compute determinant.",
        )
    var n = view.nrows()
    var lu_result = lu(view)
    ref U = lu_result[1]
    ref piv = lu_result[2]

    var d: Scalar[dtype] = 1
    # Factors of size at least 1 and factors below 1 are taken in turn, so that
    # a partial product cannot overflow or underflow unless the determinant does.
    var large = List[Scalar[dtype]]()
    var small = List[Scalar[dtype]]()
    for i in range(n):
        if abs(U._data[i * n + i]) >= 1:
            large.append(U._data[i * n + i])
        else:
            small.append(U._data[i * n + i])
    while len(large) + len(small) > 0:
        if len(small) > 0 and (abs(d) >= 1 or len(large) == 0):
            d *= small.pop()
        else:
            d *= large.pop()

    var piv_copy = List[Int](unsafe_uninit_length=n)
    for i in range(n):
        piv_copy[i] = piv[i]

    var swaps = 0
    for i in range(n):
        while piv_copy[i] != i:
            var target = piv_copy[i]
            piv_copy[i] = piv_copy[target]
            piv_copy[target] = target
            swaps += 1

    if swaps % 2 == 1:
        d = -d

    return d


def _det_bareiss[
    T: Numeric & Equatable, origin: Origin, //
](view: MatrixView[T, origin]) raises -> T:
    """Computes an exact integer determinant by Bareiss's elimination.

    Every division below is exact (Bareiss 1968, Math. Comp. 22, 565-578), so
    a division that truncates gives the right answer.
    """
    var n = view.nrows()
    var a = view.to_matrix()
    var previous = T.one()
    var negate = False
    for k in range(n):
        var p = k
        while p < n and a[p, k] == T.zero():
            p += 1
        if p == n:
            return T.zero()
        if p != k:
            for j in range(k, n):
                var t = a[k, j].copy()
                a[k, j] = a[p, j].copy()
                a[p, j] = t^
            negate = not negate
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                a[i, j] = (a[k, k] * a[i, j] - a[i, k] * a[k, j]) / previous
        previous = a[k, k].copy()
    return -previous if negate else previous^


def _det_core[
    T: Numeric & Equatable,
    origin: Origin,
    //,
    larger: def(T, T) raises thin -> Bool,
](view: MatrixView[T, origin]) raises -> T:
    """Computes the determinant of a square matrix view via LU decomposition.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the operand.
        larger: Returns whether its first argument has the larger magnitude,
            used to choose the pivot.

    Args:
        view: The square matrix or view to reduce.

    Returns:
        The determinant.

    Raises:
        ValueError: If the matrix is not square.
    """
    if view.nrows() != view.ncols():
        raise ValueError(
            function="det()",
            message="Matrix must be square to compute determinant.",
        )
    comptime if T == BigInt:
        return _det_bareiss(view)
    else:
        return _det_from_lu[larger=larger](view)


def _det_from_lu[
    T: Numeric & Equatable,
    origin: Origin,
    //,
    larger: def(T, T) raises thin -> Bool,
](view: MatrixView[T, origin]) raises -> T:
    """Computes the determinant of a view already checked to be square."""
    var n = view.nrows()
    var lu_result = _lu_core[larger=larger](view)
    ref U = lu_result[1]
    ref piv = lu_result[2]

    # As in the overload for scalars, so that no partial product overflows.
    var one = T.one()
    var d = one.copy()
    var large = List[T]()
    var small = List[T]()
    for i in range(n):
        ref x = U._data[i * n + i]
        if larger(one, x):
            small.append(x.copy())
        else:
            large.append(x.copy())
    while len(large) + len(small) > 0:
        if len(small) > 0 and (not larger(one, d) or len(large) == 0):
            d = d * small.pop()
        else:
            d = d * large.pop()

    var piv_copy = List[Int](unsafe_uninit_length=n)
    for i in range(n):
        piv_copy[i] = piv[i]

    var swaps = 0
    for i in range(n):
        while piv_copy[i] != i:
            var target = piv_copy[i]
            piv_copy[i] = piv_copy[target]
            piv_copy[target] = target
            swaps += 1

    if swaps % 2 == 1:
        d = -d

    return d^


def det[
    T: Numeric & Comparable, origin: Origin, //
](view: MatrixView[T, origin]) raises -> T:
    """Computes the determinant of a square matrix view via LU decomposition.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the operand.

    Args:
        view: The square matrix or view to reduce.

    Returns:
        The determinant.

    Raises:
        ValueError: If the matrix is not square.
    """
    return _det_core[larger=_larger_magnitude_ordered[T]](view)


def det[
    d: DType, origin: Origin, //
](view: MatrixView[Complex[d], origin]) raises -> Complex[d]:
    """Computes the determinant of a square complex matrix view.

    Parameters:
        d: The component dtype of the matrix elements.
        origin: The origin of the operand.

    Args:
        view: The square matrix or view to reduce.

    Returns:
        The determinant, itself a complex number.

    Raises:
        ValueError: If the matrix is not square.
    """
    return _det_core[larger=_larger_magnitude_complex[d]](view)


def solve[
    dtype: DType, origin_a: Origin, origin_b: Origin, //
](
    A: MatrixView[Scalar[dtype], origin_a],
    b: MatrixView[Scalar[dtype], origin_b],
) raises -> Matrix[Scalar[dtype]]:
    """Solves the linear system Ax = b for x, using LU decomposition.

    Both A and b can be matrix views. The right-hand side b can be a
    column vector (n x 1) or a matrix (n x k) for multiple right-hand sides.

    A is singular when elimination leaves an exact zero on U's diagonal, as
    in NumPy. A matrix that is only nearly singular is solved, and the
    answer is as large and as inaccurate as its condition number makes it.

    Raises:
        ValueError: If A is not square, if the shapes do not match, or if A is
            singular.
    """
    if A.nrows() != A.ncols():
        raise ValueError(
            function="solve()",
            message="Coefficient matrix A must be square.",
        )
    var n = A.nrows()
    if b.nrows() != n:
        raise ValueError(
            function="solve()",
            message="Dimensions of A and b do not match: A is "
            + String(n)
            + "x"
            + String(n)
            + " but b has "
            + String(b.nrows())
            + " rows.",
        )

    var factors = lu(A)
    return _lu_substitute(factors[0], factors[1], factors[2], b, "solve()")


def _solve_core[
    T: Numeric & Equatable,
    origin_a: Origin,
    origin_b: Origin,
    //,
    larger: def(T, T) raises thin -> Bool,
](A: MatrixView[T, origin_a], b: MatrixView[T, origin_b]) raises -> Matrix[T]:
    """Solves the linear system Ax = b for x, using LU decomposition.

    Both A and b can be matrix views. The right-hand side b can be a column
    vector (n x 1) or a matrix (n x k) for multiple right-hand sides.

    Parameters:
        T: The type of the matrix elements.
        origin_a: The origin of the coefficient matrix.
        origin_b: The origin of the right-hand side.
        larger: Returns whether its first argument has the larger magnitude,
            used to choose the pivot.

    Args:
        A: The square coefficient matrix or view.
        b: The right-hand side, with as many rows as A.

    Returns:
        A new matrix holding the solution, with the shape of b.

    Raises:
        ValueError: If A is not square, if the shapes do not match, or if A is
            singular.
    """
    if A.nrows() != A.ncols():
        raise ValueError(
            function="solve()",
            message="Coefficient matrix A must be square.",
        )
    var n = A.nrows()
    if b.nrows() != n:
        raise ValueError(
            function="solve()",
            message="Dimensions of A and b do not match: A is "
            + String(n)
            + "x"
            + String(n)
            + " but b has "
            + String(b.nrows())
            + " rows.",
        )

    var factors = _lu_core[larger=larger](A)
    return _lu_substitute_core(factors[0], factors[1], factors[2], b, "solve()")


def solve[
    T: Numeric & Comparable, origin_a: Origin, origin_b: Origin, //
](A: MatrixView[T, origin_a], b: MatrixView[T, origin_b]) raises -> Matrix[T]:
    """Solves the linear system Ax = b for x, using LU decomposition.

    Parameters:
        T: The type of the matrix elements.
        origin_a: The origin of the coefficient matrix.
        origin_b: The origin of the right-hand side.

    Args:
        A: The square coefficient matrix or view.
        b: The right-hand side, with as many rows as A.

    Returns:
        A new matrix holding the solution, with the shape of b.

    Raises:
        ValueError: If A is not square, if the shapes do not match, or if A is
            singular.
    """
    return _solve_core[larger=_larger_magnitude_ordered[T]](A, b)


def solve[
    d: DType, origin_a: Origin, origin_b: Origin, //
](
    A: MatrixView[Complex[d], origin_a], b: MatrixView[Complex[d], origin_b]
) raises -> Matrix[Complex[d]]:
    """Solves the complex linear system Ax = b for x.

    Parameters:
        d: The component dtype of the matrix elements.
        origin_a: The origin of the coefficient matrix.
        origin_b: The origin of the right-hand side.

    Args:
        A: The square coefficient matrix or view.
        b: The right-hand side, with as many rows as A.

    Returns:
        A new matrix holding the solution, with the shape of b.

    Raises:
        ValueError: If A is not square, if the shapes do not match, or if A is
            singular.
    """
    return _solve_core[larger=_larger_magnitude_complex[d]](A, b)


# ===---------------------------------------------------------------------- ===#
# Solving from an LU factorisation
# ===---------------------------------------------------------------------- ===#
# `solve` is `lu` followed by two triangular solves. `solve_lu` is the second
# half alone, for a caller who factors A once and solves for many right-hand
# sides. Both run the same helper: `_lu_substitute` over `Scalar` elements and
# `_lu_substitute_core` over the `Numeric` ones, which include `Complex`.
#
# The helpers read L and U by index rather than through `_data`, so factors
# that a caller built or reordered work too, whatever their layout.


def _check_lu_factors(
    l_rows: Int,
    l_cols: Int,
    u_rows: Int,
    u_cols: Int,
    piv: List[Int],
    b_rows: Int,
    function: String,
) raises:
    """Raises unless L, U, P and b fit together as `lu` would leave them.

    Args:
        l_rows: The number of rows of L.
        l_cols: The number of columns of L.
        u_rows: The number of rows of U.
        u_cols: The number of columns of U.
        piv: The row permutation P.
        b_rows: The number of rows of b.
        function: The public routine to name in the error.

    Raises:
        ValueError: If L or U is not square, if their sizes differ, if P is
            not a permutation of `0..n-1`, or if b does not have n rows.
    """
    var n = u_rows
    if l_rows != l_cols or u_rows != u_cols or l_rows != n:
        raise ValueError(
            function=function,
            message=String(
                "L and U must be square and of one size, got L ",
                l_rows,
                "x",
                l_cols,
                " and U ",
                u_rows,
                "x",
                u_cols,
                ".",
            ),
        )
    # An entry of P is a row index into b, read without a bounds check, so
    # it has to be checked here.
    var seen = List[Bool](length=n, fill=False)
    var is_permutation = len(piv) == n
    if is_permutation:
        for i in range(n):
            var r = piv[i]
            if r < 0 or r >= n or seen[r]:
                is_permutation = False
                break
            seen[r] = True
    if not is_permutation:
        raise ValueError(
            function=function,
            message=String(
                "P must be a permutation of 0..", n - 1, ", as `lu` returns."
            ),
        )
    if b_rows != n:
        raise ValueError(
            function=function,
            message=String(
                "Dimensions of the factors and b do not match: L and U are ",
                n,
                "x",
                n,
                " but b has ",
                b_rows,
                " rows.",
            ),
        )


def _lu_substitute[
    dtype: DType, origin_l: Origin, origin_u: Origin, origin_b: Origin, //
](
    L: MatrixView[Scalar[dtype], origin_l],
    U: MatrixView[Scalar[dtype], origin_u],
    piv: List[Int],
    b: MatrixView[Scalar[dtype], origin_b],
    function: String,
) raises -> Matrix[Scalar[dtype]]:
    """Solves `P A x = L U x = P b` given the factors of `lu`.

    Parameters:
        dtype: The dtype of the matrix elements.
        origin_l: The origin of L.
        origin_u: The origin of U.
        origin_b: The origin of the right-hand side.

    Args:
        L: The unit lower-triangular factor.
        U: The upper-triangular factor.
        piv: The row permutation: row i of `P A` is row `piv[i]` of A.
        b: The right-hand side, with as many rows as L.
        function: The public routine to name in an error.

    Returns:
        A new matrix holding the solution, with the shape of b.

    Raises:
        ValueError: If the factors and b do not fit together, or if U has a
            zero on its diagonal.
    """
    _check_divides[dtype]()
    _check_lu_factors(
        L.nrows(), L.ncols(), U.nrows(), U.ncols(), piv, b.nrows(), function
    )
    var n = U.nrows()
    var k = b.ncols()  # number of right-hand sides

    # Back substitution divides by U's diagonal. IEEE division by a zero there
    # would not fail but return infinities and NaN as if they were a solution.
    for i in range(n):
        if U[i, i] == 0:
            raise ValueError(
                function=function,
                message="Coefficient matrix A is singular.",
            )

    # Permute rows of b according to piv: Pb
    var pb_data = List[Scalar[dtype]](unsafe_uninit_length=n * k)
    for i in range(n):
        var src_row = piv[i]
        for j in range(k):
            pb_data[i * k + j] = b[src_row, j]

    # Allocate solution workspace x (n x k), row-major.
    var x_data = List[Scalar[dtype]](length=n * k, fill=0)

    # For each right-hand side column:
    for col in range(k):
        # Forward substitution: Ly = Pb  (L is unit lower-triangular)
        var y = List[Scalar[dtype]](unsafe_uninit_length=n)
        for i in range(n):
            var s: Scalar[dtype] = pb_data[i * k + col]
            for j2 in range(i):
                s -= L[i, j2] * y[j2]
            y[i] = s

        # Back substitution: Ux = y
        for i in range(n - 1, -1, -1):
            var s: Scalar[dtype] = y[i]
            for j2 in range(i + 1, n):
                s -= U[i, j2] * x_data[j2 * k + col]
            x_data[i * k + col] = s / U[i, i]

    return Matrix[Scalar[dtype]](
        buffer=x_data^,
        nrows=n,
        ncols=k,
        row_stride=k,
        col_stride=1,
    )


def _lu_substitute_core[
    T: Numeric & Equatable,
    origin_l: Origin,
    origin_u: Origin,
    origin_b: Origin,
    //,
](
    L: MatrixView[T, origin_l],
    U: MatrixView[T, origin_u],
    piv: List[Int],
    b: MatrixView[T, origin_b],
    function: String,
) raises -> Matrix[T]:
    """Solves `P A x = L U x = P b` given the factors of `lu`.

    Parameters:
        T: The type of the matrix elements.
        origin_l: The origin of L.
        origin_u: The origin of U.
        origin_b: The origin of the right-hand side.

    Args:
        L: The unit lower-triangular factor.
        U: The upper-triangular factor.
        piv: The row permutation: row i of `P A` is row `piv[i]` of A.
        b: The right-hand side, with as many rows as L.
        function: The public routine to name in an error.

    Returns:
        A new matrix holding the solution, with the shape of b.

    Raises:
        ValueError: If the factors and b do not fit together, or if U has a
            zero on its diagonal.
    """
    _check_divides[T]()
    _check_lu_factors(
        L.nrows(), L.ncols(), U.nrows(), U.ncols(), piv, b.nrows(), function
    )
    var n = U.nrows()
    var k = b.ncols()  # number of right-hand sides
    var zero = T.zero()

    for i in range(n):
        if U[i, i] == zero:
            raise ValueError(
                function=function,
                message="Coefficient matrix A is singular.",
            )

    # Permute rows of b according to piv: Pb
    var pb_data = List[T](length=n * k, fill=zero)
    for i in range(n):
        var src_row = piv[i]
        for j in range(k):
            pb_data[i * k + j] = b[src_row, j].copy()

    # Allocate solution workspace x (n x k), row-major.
    var x_data = List[T](length=n * k, fill=zero)

    # For each right-hand side column:
    for col in range(k):
        # Forward substitution: Ly = Pb  (L is unit lower-triangular)
        var y = List[T](length=n, fill=zero)
        for i in range(n):
            var s = pb_data[i * k + col].copy()
            for j2 in range(i):
                s = s - L[i, j2] * y[j2]
            y[i] = s^

        # Back substitution: Ux = y
        for i in range(n - 1, -1, -1):
            var s = y[i].copy()
            for j2 in range(i + 1, n):
                s = s - U[i, j2] * x_data[j2 * k + col]
            x_data[i * k + col] = s / U[i, i]

    return Matrix[T](
        buffer=x_data^,
        nrows=n,
        ncols=k,
        row_stride=k,
        col_stride=1,
    )


def solve_lu[
    dtype: DType, origin_b: Origin, //
](
    factors: Tuple[Matrix[Scalar[dtype]], Matrix[Scalar[dtype]], List[Int]],
    b: MatrixView[Scalar[dtype], origin_b],
) raises -> Matrix[Scalar[dtype]]:
    """Solves Ax = b for x from the LU factorisation of A.

    `factors` is the triple `(L, U, P)` that `lu(A)` returns, passed as it
    comes. `solve(A, b)` factors A on every call; with `solve_lu` you factor
    it once and solve for as many right-hand sides as you like, each costing
    two triangular solves rather than a new elimination:

    ```mojo
    var f = lu(A)
    var x1 = solve_lu(f, b1)
    var x2 = solve_lu(f, b2)
    ```

    A is singular when U has an exact zero on its diagonal, as in `solve`.

    Parameters:
        dtype: The dtype of the matrix elements.
        origin_b: The origin of the right-hand side.

    Args:
        factors: The triple `(L, U, P)` from `lu(A)`.
        b: The right-hand side, an `n x 1` column or an `n x k` matrix for
            several right-hand sides.

    Returns:
        A new matrix holding the solution, with the shape of b.

    Raises:
        ValueError: If L and U are not square and of one size, if P is not a
            permutation, if b does not have as many rows as L, or if A is
            singular.
    """
    return _lu_substitute(factors[0], factors[1], factors[2], b, "solve_lu()")


def solve_lu[
    T: Numeric & Equatable, origin_b: Origin, //
](
    factors: Tuple[Matrix[T], Matrix[T], List[Int]],
    b: MatrixView[T, origin_b],
) raises -> Matrix[T]:
    """Solves Ax = b for x from the LU factorisation of A.

    The form for arbitrary-precision and complex elements. It is as the
    floating-point overload describes; `Decimal` quotients are rounded to the
    type's precision.

    Parameters:
        T: The type of the matrix elements.
        origin_b: The origin of the right-hand side.

    Args:
        factors: The triple `(L, U, P)` from `lu(A)`.
        b: The right-hand side, an `n x 1` column or an `n x k` matrix for
            several right-hand sides.

    Returns:
        A new matrix holding the solution, with the shape of b.

    Raises:
        ValueError: If L and U are not square and of one size, if P is not a
            permutation, if b does not have as many rows as L, or if A is
            singular.
    """
    return _lu_substitute_core(
        factors[0], factors[1], factors[2], b, "solve_lu()"
    )


def inv[
    dtype: DType, origin: Origin, //
](view: MatrixView[Scalar[dtype], origin]) raises -> Matrix[Scalar[dtype]]:
    """Computes the inverse of a square matrix view using LU decomposition.

    Solves A @ X = I for X.

    Raises:
        ValueError: If the matrix is not square or is singular.
    """
    if view.nrows() != view.ncols():
        raise ValueError(
            function="inv()",
            message="Matrix must be square to compute inverse.",
        )
    var n = view.nrows()

    # Build identity matrix as RHS
    var eye_data = List[Scalar[dtype]](length=n * n, fill=0)
    for i in range(n):
        eye_data[i * n + i] = 1
    var I = Matrix[Scalar[dtype]](
        buffer=eye_data^,
        nrows=n,
        ncols=n,
        row_stride=n,
        col_stride=1,
    )

    return solve(view, I.view())


def _inv_core[
    T: Numeric & Equatable,
    origin: Origin,
    //,
    larger: def(T, T) raises thin -> Bool,
](view: MatrixView[T, origin]) raises -> Matrix[T]:
    """Computes the inverse of a square matrix view using LU decomposition.

    Solves A @ X = I for X.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the operand.
        larger: Returns whether its first argument has the larger magnitude,
            used to choose the pivot.

    Args:
        view: The square matrix or view to invert.

    Returns:
        A new matrix holding the inverse.

    Raises:
        ValueError: If the matrix is not square or is singular.
    """
    if view.nrows() != view.ncols():
        raise ValueError(
            function="inv()",
            message="Matrix must be square to compute inverse.",
        )
    var n = view.nrows()

    # Build identity matrix as RHS
    var eye_data = List[T](length=n * n, fill=T.zero())
    var one = T.one()
    for i in range(n):
        eye_data[i * n + i] = one.copy()
    var I = Matrix[T](
        buffer=eye_data^,
        nrows=n,
        ncols=n,
        row_stride=n,
        col_stride=1,
    )

    return _solve_core[larger=larger](view, I.view())


def inv[
    T: Numeric & Comparable, origin: Origin, //
](view: MatrixView[T, origin]) raises -> Matrix[T]:
    """Computes the inverse of a square matrix view using LU decomposition.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the operand.

    Args:
        view: The square matrix or view to invert.

    Returns:
        A new matrix holding the inverse.

    Raises:
        ValueError: If the matrix is not square or is singular.
    """
    return _inv_core[larger=_larger_magnitude_ordered[T]](view)


def inv[
    d: DType, origin: Origin, //
](view: MatrixView[Complex[d], origin]) raises -> Matrix[Complex[d]]:
    """Computes the inverse of a square complex matrix view.

    Parameters:
        d: The component dtype of the matrix elements.
        origin: The origin of the operand.

    Args:
        view: The square matrix or view to invert.

    Returns:
        A new matrix holding the inverse.

    Raises:
        ValueError: If the matrix is not square or is singular.
    """
    return _inv_core[larger=_larger_magnitude_complex[d]](view)


# ===---------------------------------------------------------------------- ===#
# Matrix power
# ===---------------------------------------------------------------------- ===#
# Repeated multiplication by squaring: `A ** 13` costs five products rather
# than twelve. The exponent is an `Int` because only a whole number of
# multiplications is defined; a fractional matrix power needs an
# eigendecomposition and is a different routine.


def matrix_power[
    dtype: DType, origin: Origin, //
](view: MatrixView[Scalar[dtype], origin], exponent: Int) raises -> Matrix[
    Scalar[dtype]
]:
    """Raises a square matrix to an integer power.

    `matrix_power(A, 3)` is `A @ A @ A`, `matrix_power(A, 0)` is the identity,
    and a negative exponent inverts first: `matrix_power(A, -2)` is
    `inv(A) @ inv(A)`. This is what `A ** n` calls.

    Parameters:
        dtype: The dtype behind the element type, deduced rather than written.
        origin: The origin of the input view.

    Args:
        view: The square matrix or view to raise.
        exponent: The power to raise it to. May be negative.

    Returns:
        A new matrix holding the product.

    Raises:
        ValueError: If the matrix is not square, or if a negative exponent is
            asked of a singular matrix.
    """
    if view.nrows() != view.ncols():
        raise ValueError(
            function="matrix_power()",
            message="Matrix must be square to be raised to a power.",
        )
    var n = view.nrows()

    var base: Matrix[Scalar[dtype]]
    var remaining: Int
    if exponent < 0:
        comptime if dtype.is_floating_point():
            base = inv(view)
        else:
            raise ValueError(
                function="matrix_power()",
                message=(
                    "An integer matrix has no integer inverse in general."
                    " Convert it first, e.g. `a.astype[Float64]()`."
                ),
            )
        remaining = -exponent
    else:
        base = view.to_matrix()
        remaining = exponent

    var eye_data = List[Scalar[dtype]](length=n * n, fill=0)
    for i in range(n):
        eye_data[i * n + i] = 1
    var result = Matrix[Scalar[dtype]](
        buffer=eye_data^,
        nrows=n,
        ncols=n,
        row_stride=n,
        col_stride=1,
    )

    while remaining > 0:
        if remaining % 2 == 1:
            result = linamo.routines.math.matmul(result.view(), base.view())
        remaining //= 2
        if remaining > 0:
            base = linamo.routines.math.matmul(base.view(), base.view())
    return result^


def _matrix_power_core[
    T: Numeric & Equatable,
    origin: Origin,
    //,
    larger: def(T, T) raises thin -> Bool,
](view: MatrixView[T, origin], exponent: Int) raises -> Matrix[T]:
    """Raises a square arbitrary-precision matrix to an integer power.

    `matrix_power(A, 3)` is `A @ A @ A`, `matrix_power(A, 0)` is the identity,
    and a negative exponent inverts first: `matrix_power(A, -2)` is
    `inv(A) @ inv(A)`. This is what `A ** n` calls.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the input view.
        larger: Returns whether its first argument has the larger magnitude,
            used to choose the pivot.

    Args:
        view: The square matrix or view to raise.
        exponent: The power to raise it to. May be negative.

    Returns:
        A new matrix holding the product.

    Raises:
        ValueError: If the matrix is not square, or if a negative exponent is
            asked of a singular matrix.
    """
    if view.nrows() != view.ncols():
        raise ValueError(
            function="matrix_power()",
            message="Matrix must be square to be raised to a power.",
        )
    var n = view.nrows()

    var data = List[T](length=n * n, fill=T.zero())
    for i in range(n):
        data[i * n + i] = T.one()
    var result = Matrix[T](
        buffer=data^,
        nrows=n,
        ncols=n,
        row_stride=n,
        col_stride=1,
    )

    var base: Matrix[T]
    var remaining: Int
    if exponent < 0:
        comptime if T == BigInt:
            raise ValueError(
                function="matrix_power()",
                message=(
                    "An integer matrix has no integer inverse in general."
                    " Convert it first, e.g. to a `Decimal` matrix."
                ),
            )
        else:
            base = _inv_core[larger=larger](view)
        remaining = -exponent
    else:
        base = view.to_matrix()
        remaining = exponent

    while remaining > 0:
        if remaining % 2 == 1:
            result = linamo.routines.math.matmul(result.view(), base.view())
        remaining //= 2
        if remaining > 0:
            base = linamo.routines.math.matmul(base.view(), base.view())
    return result^


def matrix_power[
    T: Numeric & Comparable, origin: Origin, //
](view: MatrixView[T, origin], exponent: Int) raises -> Matrix[T]:
    """Raises a square arbitrary-precision matrix to an integer power.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the input view.

    Args:
        view: The square matrix or view to raise.
        exponent: The power to raise it to. May be negative.

    Returns:
        A new matrix holding the product.

    Raises:
        ValueError: If the matrix is not square, or if a negative exponent is
            asked of a singular matrix.
    """
    return _matrix_power_core[larger=_larger_magnitude_ordered[T]](
        view, exponent
    )


def matrix_power[
    d: DType, origin: Origin, //
](view: MatrixView[Complex[d], origin], exponent: Int) raises -> Matrix[
    Complex[d]
]:
    """Raises a square complex matrix to an integer power.

    Parameters:
        d: The component dtype of the matrix elements.
        origin: The origin of the input view.

    Args:
        view: The square matrix or view to raise.
        exponent: The power to raise it to. May be negative.

    Returns:
        A new matrix holding the product.

    Raises:
        ValueError: If the matrix is not square, or if a negative exponent is
            asked of a singular matrix.
    """
    return _matrix_power_core[larger=_larger_magnitude_complex[d]](
        view, exponent
    )


def _check_full_rank[
    T: Copyable & Deinitable,
    dtype: DType,
    //,
    size: def(T) thin -> Scalar[dtype],
](R: Matrix[T], rows: Int) raises:
    """Raises if a column of A is, up to rounding, a combination of the ones
    before it. The diagonal of R is then negligible against the column."""
    # Capped, or a tall matrix in a narrow type would never pass.
    var eps = _machine_epsilon[dtype]()
    var tol = min(Scalar[dtype](rows) * eps, sqrt(eps))
    for k in range(R.ncols()):
        var largest = Scalar[dtype](0)
        for i in range(k + 1):
            largest = max(largest, size(R[i, k]))
        if size(R[k, k]) <= tol * largest:
            raise ValueError(
                function="lstsq()",
                message=(
                    "A does not have full column rank. Use `pinv(A) @ b` for"
                    " the solution of smallest length."
                ),
            )


def lstsq[
    dtype: DType, origin_a: Origin, origin_b: Origin, //
](
    A: MatrixView[Scalar[dtype], origin_a],
    b: MatrixView[Scalar[dtype], origin_b],
) raises -> Matrix[Scalar[dtype]]:
    """Solves the least squares problem min ||Ax - b||₂ via QR decomposition.

    Works for overdetermined systems (m >= n). For multiple right-hand
    sides, b should have shape (m x k).

    Raises:
        ValueError: If A has fewer rows than columns, if the shapes do not
            match, or if a column of A is, up to rounding, a combination of the
            others. `pinv(A) @ b` gives the shortest solution in that case.
    """
    var m = A.nrows()
    var n = A.ncols()
    if m < n:
        raise ValueError(
            function="lstsq()",
            message="Least squares requires nrows >= ncols (overdetermined).",
        )
    if b.nrows() != m:
        raise ValueError(
            function="lstsq()",
            message="Dimensions of A and b do not match: A has "
            + String(m)
            + " rows but b has "
            + String(b.nrows())
            + " rows.",
        )

    var k = b.ncols()  # number of right-hand sides

    # QR decomposition: A = Q R  (Q: m×m, R: m×n)
    var qr_result = qr(A)
    ref Q = qr_result[0]
    ref R = qr_result[1]

    _check_full_rank[size=_abs_scalar[dtype]](R, m)

    # Compute Q^T b (m×m transposed @ m×k = m×k).
    # We only need the first n rows of Q^T b.
    var qtb_data = List[Scalar[dtype]](unsafe_uninit_length=n * k)
    for i in range(n):
        for j in range(k):
            var s: Scalar[dtype] = 0
            for p in range(m):
                # Q^T[i, p] = Q[p, i]  (Q is stored row-major, m×m)
                s += Q._data[p * m + i] * b[p, j]
            qtb_data[i * k + j] = s

    # Back substitution: R1 x = (Q^T b)[:n]
    var x_data = List[Scalar[dtype]](length=n * k, fill=0)
    for col in range(k):
        for i in range(n - 1, -1, -1):
            var s: Scalar[dtype] = qtb_data[i * k + col]
            for j2 in range(i + 1, n):
                s -= R._data[i * n + j2] * x_data[j2 * k + col]
            x_data[i * k + col] = s / R._data[i * n + i]

    return Matrix[Scalar[dtype]](
        buffer=x_data^,
        nrows=n,
        ncols=k,
        row_stride=k,
        col_stride=1,
    )


def lstsq[
    d: DType, origin_a: Origin, origin_b: Origin, //
](
    A: MatrixView[Complex[d], origin_a],
    b: MatrixView[Complex[d], origin_b],
) raises -> Matrix[Complex[d]]:
    """Solves the complex least squares problem min ||Ax - b|| via QR.

    Works for overdetermined systems (m >= n). For multiple right-hand sides,
    b should have shape (m x k).

    The normal equations behind this are `conj_transpose(A) @ A`, so the
    projection uses `conj_transpose(Q)` where the real routine uses a plain
    transpose. With the ordinary transpose the residual being minimised would
    not be a sum of squared magnitudes and the answer would not be a least
    squares solution at all.

    Parameters:
        d: The component dtype of the matrix elements.
        origin_a: The origin of the coefficient matrix.
        origin_b: The origin of the right-hand side.

    Args:
        A: The coefficient matrix or view, with at least as many rows as
            columns.
        b: The right-hand side, with as many rows as A.

    Returns:
        A new matrix holding the solution.

    Raises:
        ValueError: If A has fewer rows than columns, if the shapes do not
            match, or if A is rank-deficient.
    """
    var m = A.nrows()
    var n = A.ncols()
    if m < n:
        raise ValueError(
            function="lstsq()",
            message="Least squares requires nrows >= ncols (overdetermined).",
        )
    if b.nrows() != m:
        raise ValueError(
            function="lstsq()",
            message="Dimensions of A and b do not match: A has "
            + String(m)
            + " rows but b has "
            + String(b.nrows())
            + " rows.",
        )

    var k = b.ncols()  # number of right-hand sides

    var qr_result = qr(A)
    ref Q = qr_result[0]
    ref R = qr_result[1]

    _check_full_rank[size=_abs_complex[d]](R, m)

    # (Q^H b), of which only the first n rows are needed.
    var qhb_data = List[Complex[d]](length=n * k, fill=Complex[d].zero())
    for i in range(n):
        for j in range(k):
            var s = Complex[d].zero()
            for p in range(m):
                # Q^H[i, p] is the conjugate of Q[p, i].
                s = s + Q._data[p * m + i].conj() * b[p, j]
            qhb_data[i * k + j] = s^

    # Back substitution: R1 x = (Q^H b)[:n]
    var x_data = List[Complex[d]](length=n * k, fill=Complex[d].zero())
    for col in range(k):
        for i in range(n - 1, -1, -1):
            var s = qhb_data[i * k + col].copy()
            for j2 in range(i + 1, n):
                s = s - R._data[i * n + j2] * x_data[j2 * k + col]
            # A zero on R's diagonal means a rank-deficient A; the element
            # type's division raises rather than returning an infinity.
            x_data[i * k + col] = s / R._data[i * n + i]

    return Matrix[Complex[d]](
        buffer=x_data^,
        nrows=n,
        ncols=k,
        row_stride=k,
        col_stride=1,
    )


# ===---------------------------------------------------------------------- ===#
# Singular value decomposition
# ===---------------------------------------------------------------------- ===#
# One-sided Jacobi, or Hestenes' method: rotate pairs of columns of a working
# copy W of A until every pair is orthogonal, accumulating the rotations in V.
# Then A V = W has orthogonal columns, so the singular values are the column
# norms and the left singular vectors are the normalised columns.
#
#   Hestenes, M. R. (1958), "Inversion of matrices by biorthogonalization and
#   related results", J. SIAM 6(1), 51-90, doi:10.1137/0106005. The method's
#   origin.
#   Demmel, J. and Veselic, K. (1992), "Jacobi's method is more accurate than
#   QR", SIAM J. Matrix Anal. Appl. 13(4), 1204-1245, Algorithm 4.1
#   (right-handed Jacobi for the singular value problem).
#   Golub, G. H. and Van Loan, C. F., "Matrix Computations", 4th ed., Sec. 8.6
#   (Computing the SVD).
#   LAPACK `dgesvj` (Drmac and Veselic), netlib 3.12: the source of the
#   tolerance, the sweep limit and the rotation's `theta`, `t`, `cs`, `sn`.
#
# Why this method here. It is short, it needs no bidiagonalisation, and
# Demmel and Veselic (Sec. 4) prove it computes the singular values to high
# *relative* accuracy, which a bidiagonalising method does not promise. It is
# slower than Golub-Kahan-Reinsch by a modest constant, which is the right
# trade for the small and medium matrices Linamo targets.
#
# Layout. The working copy and V are column-major lists, because every step
# of the method walks down two columns. The public routine converts to the
# row-major `Matrix` the other decompositions return.
#
# A wide matrix (m < n) is factored through its conjugate transpose: if
# A^H = U2 S V2^H then A = V2 S U2^H. So the core only ever sees a matrix with
# at least as many rows as columns, and the two cases differ in how the
# result is unpacked, not in any arithmetic.
#
# The complex core keeps real and imaginary parts in separate lists. The
# rotation is the real one after multiplying column q by the conjugate of the
# phase of gamma = w_p^H w_q, which makes that inner product real and positive;
# the same scaling goes on V, so V stays unitary. The tests check this by
# reconstruction, by unitarity and against the real embedding.
#
# Scaling. The working copy is first divided by a power of two that puts its
# largest magnitude in [1, 2), and S is multiplied back at the end (see
# `_power_of_two_below`). Without it the squared column norms overflow for
# entries above about 1e154 in float64 and underflow below about 1e-154,
# although the singular values themselves are representable.

comptime _SVD_MAX_SWEEPS = 30
"""The most sweeps over all column pairs before `svd` gives up.

LAPACK's `dgesvj` allows 30 and reports non-convergence beyond it (netlib
3.12, `dgesvj.f`, `PARAMETER (NSWEEP = 30)`). Cyclic Jacobi converges
quadratically in the end and typically needs 5 to 10 sweeps (Demmel and
Veselic 1992 report "a little over 5" for their example in Sec. 5), so 30 is
a safety net that a healthy matrix does not touch.
"""


def _svd_tol[dtype: DType](rows: Int) -> Scalar[dtype]:
    """Returns the orthogonality threshold for a matrix of `rows` rows.

    This is `sqrt(rows) * eps`, where `eps` is the unit roundoff `2^-(p+1)` for
    a `p`-bit significand, which is `dlamch('E')`. It is LAPACK's default
    `dgesvj` threshold, `TOL = CTOL * EPS` with `CTOL = sqrt(M)` (netlib 3.12,
    `dgesvj.f`). The factor `sqrt(rows)` is there because the inner product of
    two columns accumulates `rows` rounding errors, so the cosine of the angle
    between them cannot be resolved below about that. Demmel and Veselic
    (1992, Alg. 4.1) leave `tol` to the user and suggest machine precision.

    Parameters:
        dtype: The dtype of the elements.

    Args:
        rows: The number of rows of the working matrix.

    Returns:
        The threshold on `|w_p^H w_q| / (|w_p| |w_q|)`.
    """
    comptime unit_roundoff = Scalar[dtype](1) / Scalar[dtype](
        1 << (FPUtils[dtype].mantissa_width() + 1)
    )
    return sqrt(Scalar[dtype](rows)) * unit_roundoff


@always_inline
def _jacobi_cs[
    dtype: DType
](alpha: Scalar[dtype], beta: Scalar[dtype], gamma: Scalar[dtype]) -> Tuple[
    Scalar[dtype], Scalar[dtype]
]:
    """Returns `(cs, sn)`, the rotation that orthogonalises two columns.

    With `alpha = |w_p|^2`, `beta = |w_q|^2` and `gamma = w_p . w_q` (real, and
    non-zero), the new columns `cs*w_p - sn*w_q` and `sn*w_p + cs*w_q` have
    inner product `cs*sn*(alpha - beta) + (cs^2 - sn^2)*gamma`. Setting that to
    zero gives `t^2 + 2*zeta*t - 1 = 0` for `t = sn/cs` and
    `zeta = (beta - alpha) / (2*gamma)`, and the root of smaller magnitude,
    `t = sign(zeta) / (|zeta| + sqrt(1 + zeta^2))`, is the one with
    `|angle| <= pi/4`. This is `dgesvj`'s `theta`, `t`, `cs`, `sn` up to the
    sign convention, and Demmel and Veselic 1992, Alg. 4.1.

    Parameters:
        dtype: The dtype of the elements.

    Args:
        alpha: The squared norm of column p.
        beta: The squared norm of column q.
        gamma: The inner product of the two columns.

    Returns:
        The cosine and sine of the rotation.
    """
    var zeta = (beta - alpha) / (2 * gamma)
    var sign = Scalar[dtype](1)
    if zeta < 0:
        sign = -1
    # sqrt(1 + zeta^2), taken so that a large zeta is never squared: an
    # overflow there would give t = 0, a rotation that changes nothing.
    var az = abs(zeta)
    var root = sqrt(1 + az * az)
    if az > 1:
        root = az * sqrt(1 + (1 / az) * (1 / az))
    var t = sign / (az + root)
    var cs = 1 / sqrt(1 + t * t)
    return (cs, t * cs)


def _descending_order[dtype: DType](values: List[Scalar[dtype]]) -> List[Int]:
    """Returns the indices that sort `values` into descending order.

    An insertion sort, which is stable and costs `O(n^2)` against the
    `O(n^3)` of the sweeps. Ties keep their original order.

    Parameters:
        dtype: The dtype of the elements.

    Args:
        values: The values to order.

    Returns:
        A permutation `p` with `values[p[0]] >= values[p[1]] >= ...`.
    """
    var order = List[Int](length=len(values), fill=0)
    for i in range(len(values)):
        var j = i
        while j > 0 and values[order[j - 1]] < values[i]:
            order[j] = order[j - 1]
            j -= 1
        order[j] = i
    return order^


def _max_abs_or_raise[
    dtype: DType
](values: List[Scalar[dtype]]) raises -> Scalar[dtype]:
    """Returns the largest magnitude in `values`, raising on NaN or infinity.

    Parameters:
        dtype: The dtype of the elements.

    Args:
        values: The elements to scan.

    Returns:
        The largest absolute value, or zero for an empty list.

    Raises:
        ValueError: If an element is not finite.
    """
    var largest = Scalar[dtype](0)
    for i in range(len(values)):
        if not Bool(isfinite(values[i])):
            raise ValueError(
                function="svd()",
                message="Matrix contains NaN or infinity.",
            )
        var magnitude = abs(values[i])
        if magnitude > largest:
            largest = magnitude
    return largest


def _power_of_two_below[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:
    """Returns the largest power of two not above `x`, or 1 if `x` is zero.

    The working matrix is divided by this before the sweeps, which puts its
    largest magnitude in [1, 2). The squared column norms then neither
    overflow nor, as a whole, underflow, whatever the size of the entries,
    and since the divisor is a power of two the division is exact: the result
    is the one the unscaled matrix would give in unbounded exponent range.
    LAPACK's `dgesvj` rescales for the same reason.

    Parameters:
        dtype: The dtype of the elements.

    Args:
        x: A finite, non-negative value.

    Returns:
        The scale to divide the matrix by and to multiply `S` by.
    """
    var p = Scalar[dtype](1)
    if x == 0:
        return p
    while p > x:
        p /= 2
    # At the top of the range `p * 2` is infinite and the loop stops.
    while p * 2 <= x:
        p *= 2
    return p


def _negligible[dtype: DType]() -> Scalar[dtype]:
    """Returns the squared column norm below which a column counts as zero.

    This is about the smallest normal number. With the largest entry scaled
    into [1, 2), a column below it is smaller than the largest by more than
    the square root of the whole floating-point range (1e-154 in float64), and
    its squared norm is subnormal or zero, too inexact to steer a rotation.
    Such a column is left alone and reported with its norm, which is taken
    from its entries divided by the largest of them, so that the squares do
    not underflow. The absolute error is far below one unit of roundoff of
    the largest singular value.

    Parameters:
        dtype: The dtype of the elements.

    Returns:
        The threshold on the squared norm.
    """
    return 4 / max_finite[dtype]()


def _complete_real[
    dtype: DType
](mut u: List[Scalar[dtype]], rows: Int, known: Int, total: Int):
    """Fills columns `known` to `total - 1` of `u` to extend an orthonormal set.

    `u` is column-major `rows x total`, and its first `known` columns are
    orthonormal. For each missing column the standard basis vector `e_i` whose
    row of `u` has the least squared norm is orthogonalised against the
    columns so far, twice, and normalised. The squared norms of the rows sum
    to the number of known columns `c < rows`, so the least is at most `c /
    rows` and the residual of that `e_i` has norm at least
    `sqrt((rows - c) / rows) >= 1 / sqrt(rows)`: it cannot cancel away. The
    second pass is the usual reorthogonalisation that keeps the result
    orthogonal to working precision. Both are assumptions of this routine, not
    taken from a source.

    Parameters:
        dtype: The dtype of the elements.

    Args:
        u: The column-major buffer to extend in place.
        rows: The number of rows.
        known: The number of leading columns already set.
        total: The number of columns wanted.
    """
    var rown = List[Scalar[dtype]](length=rows, fill=0)
    for j in range(known):
        for i in range(rows):
            rown[i] += u[j * rows + i] * u[j * rows + i]
    for c in range(known, total):
        var best = 0
        for i in range(1, rows):
            if rown[i] < rown[best]:
                best = i
        for i in range(rows):
            u[c * rows + i] = 0
        u[c * rows + best] = 1
        for _pass in range(2):
            for j in range(c):
                var dot = Scalar[dtype](0)
                for i in range(rows):
                    dot += u[j * rows + i] * u[c * rows + i]
                for i in range(rows):
                    u[c * rows + i] -= dot * u[j * rows + i]
        var nrm = Scalar[dtype](0)
        for i in range(rows):
            nrm += u[c * rows + i] * u[c * rows + i]
        nrm = sqrt(nrm)
        for i in range(rows):
            u[c * rows + i] /= nrm
            rown[i] += u[c * rows + i] * u[c * rows + i]


def _svd_real_core[
    dtype: DType
](mut w: List[Scalar[dtype]], rows: Int, cols: Int, full: Bool) raises -> Tuple[
    List[Scalar[dtype]], List[Scalar[dtype]], List[Scalar[dtype]]
]:
    """Runs one-sided Jacobi on the column-major `rows x cols` matrix `w`.

    Requires `rows >= cols`. `w` is overwritten.

    Parameters:
        dtype: The dtype of the elements.

    Args:
        w: The working matrix, column-major.
        rows: The number of rows, at least `cols`.
        cols: The number of columns.
        full: Whether `U` is `rows x rows` rather than `rows x cols`.

    Returns:
        The triple `(U, S, V)`: `U` is column-major `rows x ucols`, `S`
        holds `cols` descending singular values, and `V` is column-major
        `cols x cols`, so that `A = U[:, :cols] diag(S) V^T`.

    Raises:
        ValueError: If the input is not finite, or if the sweeps do not
            converge.
    """
    # See "Scaling" in the section comment.
    var scale = _power_of_two_below(_max_abs_or_raise(w))
    if scale != 1:
        for i in range(rows * cols):
            w[i] /= scale
    var negligible = _negligible[dtype]()

    var v = List[Scalar[dtype]](length=cols * cols, fill=0)
    for i in range(cols):
        v[i * cols + i] = 1

    var tol = _svd_tol[dtype](rows)
    var converged = False
    for _sweep in range(_SVD_MAX_SWEEPS):
        var rotated = False
        for p in range(cols - 1):
            for q in range(p + 1, cols):
                var alpha = Scalar[dtype](0)
                var beta = Scalar[dtype](0)
                var gamma = Scalar[dtype](0)
                for i in range(rows):
                    var x = w[p * rows + i]
                    var y = w[q * rows + i]
                    alpha += x * x
                    beta += y * y
                    gamma += x * y
                # A zero or negligible column takes no part: see `_negligible`.
                if alpha < negligible or beta < negligible:
                    continue
                # Demmel and Veselic 1992, Alg. 4.1: the pair is orthogonal
                # when |gamma| / sqrt(alpha * beta) <= tol. The two roots are
                # taken apart so that the product cannot underflow.
                if abs(gamma) <= tol * sqrt(alpha) * sqrt(beta):
                    continue
                rotated = True
                var rot = _jacobi_cs(alpha, beta, gamma)
                var cs = rot[0]
                var sn = rot[1]
                for i in range(rows):
                    var x = w[p * rows + i]
                    var y = w[q * rows + i]
                    w[p * rows + i] = cs * x - sn * y
                    w[q * rows + i] = sn * x + cs * y
                for i in range(cols):
                    var x = v[p * cols + i]
                    var y = v[q * cols + i]
                    v[p * cols + i] = cs * x - sn * y
                    v[q * cols + i] = sn * x + cs * y
        if not rotated:
            converged = True
            break
    if not converged:
        raise ValueError(
            function="svd()",
            message="Jacobi iteration did not converge in "
            + String(_SVD_MAX_SWEEPS)
            + " sweeps.",
        )

    # The singular values are the norms of the columns, which are now
    # orthogonal.
    var norms = List[Scalar[dtype]](length=cols, fill=0)
    for j in range(cols):
        var s = Scalar[dtype](0)
        for i in range(rows):
            s += w[j * rows + i] * w[j * rows + i]
        norms[j] = sqrt(s)
        if s < sqrt(negligible):
            # The squares are near or below the underflow threshold, so sum
            # them after dividing by the largest entry.
            var largest = Scalar[dtype](0)
            for i in range(rows):
                largest = max(largest, abs(w[j * rows + i]))
            if largest > 0:
                var scaled = Scalar[dtype](0)
                for i in range(rows):
                    var x = w[j * rows + i] / largest
                    scaled += x * x
                norms[j] = largest * sqrt(scaled)
    # Each rotation leaves V's columns off unit length by a rounding error, and
    # W's by the same factor. Divide both by it.
    for j in range(cols):
        var s = Scalar[dtype](0)
        for i in range(cols):
            s += v[j * cols + i] * v[j * cols + i]
        s = sqrt(s)
        norms[j] /= s
        for i in range(cols):
            v[j * cols + i] /= s
        for i in range(rows):
            w[j * rows + i] /= s

    var order = _descending_order(norms)
    var least_norm = sqrt(negligible)

    var ucols = rows if full else cols
    var u = List[Scalar[dtype]](length=rows * ucols, fill=0)
    var sv = List[Scalar[dtype]](length=cols, fill=0)
    var vs = List[Scalar[dtype]](length=cols * cols, fill=0)
    var known = 0
    for k in range(cols):
        var j = order[k]
        sv[k] = norms[j] * scale
        for i in range(cols):
            vs[k * cols + i] = v[j * cols + i]
        # A zero or negligible column has no left singular vector of its own
        # (a negligible one was never orthogonalised). These sort last, so
        # the columns still unset are one tail.
        if norms[j] >= least_norm:
            for i in range(rows):
                u[k * rows + i] = w[j * rows + i] / norms[j]
            known = k + 1
    _complete_real(u, rows, known, ucols)
    return (u^, sv^, vs^)


def _complete_complex[
    d: DType
](
    mut ur: List[Scalar[d]],
    mut ui: List[Scalar[d]],
    rows: Int,
    known: Int,
    total: Int,
):
    """Extends an orthonormal set of complex columns, as `_complete_real`.

    The real and imaginary parts are in `ur` and `ui`, column-major. The
    inner product conjugates the first factor, and the argument for the
    choice of `e_i` and for the second pass is the real one verbatim.

    Parameters:
        d: The component dtype.

    Args:
        ur: The real parts, extended in place.
        ui: The imaginary parts, extended in place.
        rows: The number of rows.
        known: The number of leading columns already set.
        total: The number of columns wanted.
    """
    var rown = List[Scalar[d]](length=rows, fill=0)
    for j in range(known):
        for i in range(rows):
            var k = j * rows + i
            rown[i] += ur[k] * ur[k] + ui[k] * ui[k]
    for c in range(known, total):
        var best = 0
        for i in range(1, rows):
            if rown[i] < rown[best]:
                best = i
        for i in range(rows):
            ur[c * rows + i] = 0
            ui[c * rows + i] = 0
        ur[c * rows + best] = 1
        for _pass in range(2):
            for j in range(c):
                # dot = u_j^H u_c
                var dr = Scalar[d](0)
                var di = Scalar[d](0)
                for i in range(rows):
                    var a = j * rows + i
                    var b = c * rows + i
                    dr += ur[a] * ur[b] + ui[a] * ui[b]
                    di += ur[a] * ui[b] - ui[a] * ur[b]
                for i in range(rows):
                    var a = j * rows + i
                    var b = c * rows + i
                    ur[b] -= dr * ur[a] - di * ui[a]
                    ui[b] -= dr * ui[a] + di * ur[a]
        var nrm = Scalar[d](0)
        for i in range(rows):
            var b = c * rows + i
            nrm += ur[b] * ur[b] + ui[b] * ui[b]
        nrm = sqrt(nrm)
        for i in range(rows):
            var b = c * rows + i
            ur[b] /= nrm
            ui[b] /= nrm
            rown[i] += ur[b] * ur[b] + ui[b] * ui[b]


def _svd_complex_core[
    d: DType
](
    mut wr: List[Scalar[d]],
    mut wi: List[Scalar[d]],
    rows: Int,
    cols: Int,
    full: Bool,
) raises -> Tuple[
    List[Scalar[d]],
    List[Scalar[d]],
    List[Scalar[d]],
    List[Scalar[d]],
    List[Scalar[d]],
]:
    """Runs one-sided Jacobi on a complex column-major `rows x cols` matrix.

    The complex twin of `_svd_real_core`, with the real and imaginary parts
    of `w` in `wr` and `wi`. Requires `rows >= cols`. Both are overwritten.

    Parameters:
        d: The component dtype.

    Args:
        wr: The real parts of the working matrix.
        wi: The imaginary parts of the working matrix.
        rows: The number of rows, at least `cols`.
        cols: The number of columns.
        full: Whether `U` is `rows x rows` rather than `rows x cols`.

    Returns:
        The tuple `(Ur, Ui, S, Vr, Vi)`: the real and imaginary parts of the
        column-major `U` (`rows x ucols`), the real descending singular
        values, and the parts of the column-major `V` (`cols x cols`), so
        that `A = U[:, :cols] diag(S) V^H`.

    Raises:
        ValueError: If the input is not finite, or if the sweeps do not
            converge.
    """
    var largest_re = _max_abs_or_raise(wr)
    var largest_im = _max_abs_or_raise(wi)
    var scale = _power_of_two_below(
        largest_re if largest_re > largest_im else largest_im
    )
    if scale != 1:
        for i in range(rows * cols):
            wr[i] /= scale
            wi[i] /= scale
    var negligible = _negligible[d]()

    var vr = List[Scalar[d]](length=cols * cols, fill=0)
    var vi = List[Scalar[d]](length=cols * cols, fill=0)
    for i in range(cols):
        vr[i * cols + i] = 1

    var tol = _svd_tol[d](rows)
    var converged = False
    for _sweep in range(_SVD_MAX_SWEEPS):
        var rotated = False
        for p in range(cols - 1):
            for q in range(p + 1, cols):
                var alpha = Scalar[d](0)
                var beta = Scalar[d](0)
                var gr = Scalar[d](0)
                var gi = Scalar[d](0)
                for i in range(rows):
                    var a = p * rows + i
                    var b = q * rows + i
                    alpha += wr[a] * wr[a] + wi[a] * wi[a]
                    beta += wr[b] * wr[b] + wi[b] * wi[b]
                    # gamma = w_p^H w_q
                    gr += wr[a] * wr[b] + wi[a] * wi[b]
                    gi += wr[a] * wi[b] - wi[a] * wr[b]
                if alpha < negligible or beta < negligible:
                    continue
                # |gamma|, with the larger part factored out so that two
                # small parts do not square into an underflow.
                var gbig = abs(gr) if abs(gr) > abs(gi) else abs(gi)
                if gbig == 0:
                    continue
                var gabs = gbig * sqrt(
                    (gr / gbig) * (gr / gbig) + (gi / gbig) * (gi / gbig)
                )
                # Same test as the real core, on |gamma|.
                if gabs <= tol * sqrt(alpha) * sqrt(beta):
                    continue
                rotated = True
                # u = gamma / |gamma|. Scaling column q by conj(u) makes the
                # inner product |gamma|, and the rotation is the real one.
                var ur = gr / gabs
                var ui = gi / gabs
                var rot = _jacobi_cs(alpha, beta, gabs)
                var cs = rot[0]
                var sn = rot[1]
                for i in range(rows):
                    var a = p * rows + i
                    var b = q * rows + i
                    var yr = ur * wr[b] + ui * wi[b]
                    var yi = ur * wi[b] - ui * wr[b]
                    var xr = wr[a]
                    var xi = wi[a]
                    wr[a] = cs * xr - sn * yr
                    wi[a] = cs * xi - sn * yi
                    wr[b] = sn * xr + cs * yr
                    wi[b] = sn * xi + cs * yi
                for i in range(cols):
                    var a = p * cols + i
                    var b = q * cols + i
                    var yr = ur * vr[b] + ui * vi[b]
                    var yi = ur * vi[b] - ui * vr[b]
                    var xr = vr[a]
                    var xi = vi[a]
                    vr[a] = cs * xr - sn * yr
                    vi[a] = cs * xi - sn * yi
                    vr[b] = sn * xr + cs * yr
                    vi[b] = sn * xi + cs * yi
        if not rotated:
            converged = True
            break
    if not converged:
        raise ValueError(
            function="svd()",
            message="Jacobi iteration did not converge in "
            + String(_SVD_MAX_SWEEPS)
            + " sweeps.",
        )

    var norms = List[Scalar[d]](length=cols, fill=0)
    for j in range(cols):
        var s = Scalar[d](0)
        for i in range(rows):
            var k = j * rows + i
            s += wr[k] * wr[k] + wi[k] * wi[k]
        norms[j] = sqrt(s)
        if s < sqrt(negligible):
            # The squares are near or below the underflow threshold, so sum
            # them after dividing by the largest component.
            var largest = Scalar[d](0)
            for i in range(rows):
                var k = j * rows + i
                largest = max(largest, max(abs(wr[k]), abs(wi[k])))
            if largest > 0:
                var scaled = Scalar[d](0)
                for i in range(rows):
                    var k = j * rows + i
                    var x = wr[k] / largest
                    var y = wi[k] / largest
                    scaled += x * x + y * y
                norms[j] = largest * sqrt(scaled)
    var order = _descending_order(norms)
    var least_norm = sqrt(negligible)

    var ucols = rows if full else cols
    var ur_out = List[Scalar[d]](length=rows * ucols, fill=0)
    var ui_out = List[Scalar[d]](length=rows * ucols, fill=0)
    var sv = List[Scalar[d]](length=cols, fill=0)
    var vr_out = List[Scalar[d]](length=cols * cols, fill=0)
    var vi_out = List[Scalar[d]](length=cols * cols, fill=0)
    var known = 0
    for k in range(cols):
        var j = order[k]
        sv[k] = norms[j] * scale
        for i in range(cols):
            vr_out[k * cols + i] = vr[j * cols + i]
            vi_out[k * cols + i] = vi[j * cols + i]
        if norms[j] >= least_norm:
            for i in range(rows):
                ur_out[k * rows + i] = wr[j * rows + i] / norms[j]
                ui_out[k * rows + i] = wi[j * rows + i] / norms[j]
            known = k + 1
    _complete_complex(ur_out, ui_out, rows, known, ucols)
    return (ur_out^, ui_out^, sv^, vr_out^, vi_out^)


def svd[
    dtype: DType, origin: Origin, //
](
    view: MatrixView[Scalar[dtype], origin], *, full_matrices: Bool = True
) raises -> Tuple[
    Matrix[Scalar[dtype]], List[Scalar[dtype]], Matrix[Scalar[dtype]]
]:
    """Computes the singular value decomposition: A = U diag(S) Vh.

    The result follows `numpy.linalg.svd`. The singular values `S` are
    non-negative and in descending order. `U` and `Vh` have orthonormal
    columns and rows. With `k = min(m, n)`, an `m x n` matrix gives:

    - `full_matrices=True` (the default): `U` is `m x m`, `Vh` is `n x n`.
    - `full_matrices=False`: `U` is `m x k` and `Vh` is `k x n`.

    The singular vectors are unique only up to a sign (or, for repeated
    singular values, a rotation), so compare `S` or the reconstruction with
    other libraries, not `U` and `Vh`. Where `A` has fewer than `k` non-zero
    singular values, or `full_matrices` asks for more columns than `k`, the
    vectors that `A` does not determine are filled in so that `U` stays
    orthonormal.

    `S` is a list, as `diag`'s result is; `diag(S)` builds the matrix.

    The method is one-sided Jacobi (Hestenes), which computes the singular
    values to high relative accuracy (Demmel and Veselic 1992). Its cost is
    a few sweeps of `O(m n^2)`, so it suits small and medium matrices. It is
    done when every pair of columns has a cosine below `sqrt(m) * eps`; if
    that takes more than 30 sweeps it raises, as NumPy does. The input is
    scaled by a power of two first, so entries of any finite magnitude are
    safe. An entry smaller than the largest by more than the range of the
    dtype (about 1e-308 in float64) is lost in that scaling, and a singular
    value that small comes back as zero.

    The element type must be floating-point: the method takes square roots,
    and an integer matrix would be truncated. Integer dtypes are refused at
    compile time; convert first, e.g. `m.astype[Float64]()`.

    Parameters:
        dtype: The data type of the matrix elements. Must be floating-point.
        origin: The origin of the operand.

    Args:
        view: The matrix or view to decompose.
        full_matrices: Whether `U` and `Vh` are square.

    Returns:
        The triple `(U, S, Vh)`: `U` and `Vh` are new row-major matrices
        and `S` the `k` singular values.

    Raises:
        ValueError: If the matrix holds a NaN or an infinity, or if the
            iteration does not converge.
    """
    comptime assert dtype.is_floating_point(), (
        "svd needs a floating-point element type: it takes square roots, and"
        " an integer matrix would be truncated. Convert first, e.g."
        " `m.astype[Float64]()`."
    )
    var m = view.nrows()
    var n = view.ncols()

    # Factor the tall orientation: A itself if m >= n, else A^T (real).
    var tall = m >= n
    var rows = m if tall else n
    var cols = n if tall else m
    var w = List[Scalar[dtype]](length=rows * cols, fill=0)
    for j in range(cols):
        for i in range(rows):
            w[j * rows + i] = view[i, j] if tall else view[j, i]
    var ucols = rows if full_matrices else cols
    var res = _svd_real_core[dtype](w, rows, cols, full_matrices)
    ref ubuf = res[0]
    ref vbuf = res[2]

    # tall: U = ubuf (m x ucols), Vh = vbuf^T (n x n).
    # wide: U = vbuf (m x m), Vh = ubuf^T (ucols x n).
    var ur = m
    var uc = ucols if tall else m
    var vr = n if tall else ucols
    var vc = n
    var u_data = List[Scalar[dtype]](length=ur * uc, fill=0)
    var vh_data = List[Scalar[dtype]](length=vr * vc, fill=0)
    for i in range(ur):
        for j in range(uc):
            u_data[i * uc + j] = ubuf[j * m + i] if tall else vbuf[j * m + i]
    for i in range(vr):
        for j in range(vc):
            vh_data[i * vc + j] = vbuf[i * n + j] if tall else ubuf[i * n + j]
    return (
        Matrix[Scalar[dtype]](
            buffer=u_data^, nrows=ur, ncols=uc, row_stride=uc, col_stride=1
        ),
        res[1].copy(),
        Matrix[Scalar[dtype]](
            buffer=vh_data^, nrows=vr, ncols=vc, row_stride=vc, col_stride=1
        ),
    )


def svd[
    d: DType, origin: Origin, //
](
    view: MatrixView[Complex[d], origin], *, full_matrices: Bool = True
) raises -> Tuple[Matrix[Complex[d]], List[Scalar[d]], Matrix[Complex[d]]]:
    """Computes the singular value decomposition of a complex matrix.

    As the real overload, with `Vh` the conjugate transpose of `V`: `U` and
    `Vh` are unitary (`conj_transpose(U) @ U` is the identity, and so for
    `Vh`) and `A = U diag(S) Vh`. The singular values are real, as is `S`.

    Parameters:
        d: The component dtype of the matrix elements.
        origin: The origin of the operand.

    Args:
        view: The matrix or view to decompose.
        full_matrices: Whether `U` and `Vh` are square.

    Returns:
        The triple `(U, S, Vh)`.

    Raises:
        ValueError: If the matrix holds a NaN or an infinity, or if the
            iteration does not converge.
    """
    var m = view.nrows()
    var n = view.ncols()

    # Factor the tall orientation: A itself if m >= n, else A^H.
    var tall = m >= n
    var rows = m if tall else n
    var cols = n if tall else m
    var wr = List[Scalar[d]](length=rows * cols, fill=0)
    var wi = List[Scalar[d]](length=rows * cols, fill=0)
    for j in range(cols):
        for i in range(rows):
            if tall:
                wr[j * rows + i] = view[i, j].re()
                wi[j * rows + i] = view[i, j].im()
            else:
                wr[j * rows + i] = view[j, i].re()
                wi[j * rows + i] = -view[j, i].im()
    var ucols = rows if full_matrices else cols
    var res = _svd_complex_core[d](wr, wi, rows, cols, full_matrices)
    ref ubr = res[0]
    ref ubi = res[1]
    ref vbr = res[3]
    ref vbi = res[4]

    # tall: U = ub (m x ucols), Vh = conj(vb^T) (n x n).
    # wide: U = vb (m x m), Vh = conj(ub^T) (ucols x n).
    var nr = m
    var nc = ucols if tall else m
    var pr = n if tall else ucols
    var pc = n
    var u_data = List[Complex[d]](length=nr * nc, fill=Complex[d].zero())
    var vh_data = List[Complex[d]](length=pr * pc, fill=Complex[d].zero())
    for i in range(nr):
        for j in range(nc):
            if tall:
                u_data[i * nc + j] = Complex[d](ubr[j * m + i], ubi[j * m + i])
            else:
                u_data[i * nc + j] = Complex[d](vbr[j * m + i], vbi[j * m + i])
    for i in range(pr):
        for j in range(pc):
            if tall:
                vh_data[i * pc + j] = Complex[d](
                    vbr[i * n + j], -vbi[i * n + j]
                )
            else:
                vh_data[i * pc + j] = Complex[d](
                    ubr[i * n + j], -ubi[i * n + j]
                )
    return (
        Matrix[Complex[d]](
            buffer=u_data^, nrows=nr, ncols=nc, row_stride=nc, col_stride=1
        ),
        res[2].copy(),
        Matrix[Complex[d]](
            buffer=vh_data^, nrows=pr, ncols=pc, row_stride=pc, col_stride=1
        ),
    )


# ===---------------------------------------------------------------------- ===#
# Symmetry
# ===---------------------------------------------------------------------- ===#
# As SciPy's `scipy.linalg.issymmetric`: a non-square matrix raises, an empty
# one is symmetric, the comparison is exact unless a tolerance is given, and a
# complex matrix is compared with its plain transpose, not the conjugate one.
# Only the pairs above the diagonal are compared; an entry on the diagonal
# faces itself.


def _check_square_for_symmetry(nrows: Int, ncols: Int) raises:
    """Raises unless the matrix is square.

    Args:
        nrows: The number of rows.
        ncols: The number of columns.

    Raises:
        ValueError: If `nrows != ncols`.
    """
    if nrows != ncols:
        raise ValueError(
            function="issymmetric()",
            message=String(
                "Matrix must be square, got ", nrows, "x", ncols, "."
            ),
        )


def issymmetric[
    dtype: DType, origin: Origin, //
](
    view: MatrixView[Scalar[dtype], origin],
    *,
    atol: Float64 = 0,
    rtol: Float64 = 0,
) raises -> Bool:
    """Returns whether a square matrix equals its transpose.

    With the default tolerances the test is exact: every `a[i, j]` must equal
    `a[j, i]`. Given `atol` or `rtol`, a pair passes if
    `|a[i, j] - a[j, i]| <= atol + rtol * |a[j, i]|`, as in `numpy.allclose`.
    Equal infinities match; a NaN off the diagonal never does.

    Parameters:
        dtype: The dtype of the matrix elements.
        origin: The origin of the operand.

    Args:
        view: The square matrix or view to test.
        atol: The absolute tolerance. Defaults to 0.
        rtol: The relative tolerance. Defaults to 0.

    Returns:
        True if the matrix is symmetric within the tolerances.

    Raises:
        ValueError: If the matrix is not square.
    """
    _check_square_for_symmetry(view.nrows(), view.ncols())
    var exact = atol == 0 and rtol == 0
    for i in range(view.nrows()):
        for j in range(i + 1, view.ncols()):
            var a = view[i, j]
            var b = view[j, i]
            if a == b:
                continue
            if exact:
                return False
            var fa = Float64(a)
            var fb = Float64(b)
            # Written as `not (<=)` so that a NaN, for which `<=` is false,
            # fails the test rather than passing it.
            if not (abs(fa - fb) <= atol + rtol * abs(fb)):
                return False
    return True


def issymmetric[
    d: DType, origin: Origin, //
](
    view: MatrixView[Complex[d], origin],
    *,
    atol: Float64 = 0,
    rtol: Float64 = 0,
) raises -> Bool:
    """Returns whether a square complex matrix equals its plain transpose.

    This is symmetry, `a[i, j] == a[j, i]`, not Hermitian symmetry, which
    compares with the conjugate. The tolerances are as in the floating-point
    overload, applied to magnitudes:
    `|a[i, j] - a[j, i]| <= atol + rtol * |a[j, i]|`.

    Parameters:
        d: The component dtype of the matrix elements.
        origin: The origin of the operand.

    Args:
        view: The square matrix or view to test.
        atol: The absolute tolerance. Defaults to 0.
        rtol: The relative tolerance. Defaults to 0.

    Returns:
        True if the matrix is symmetric within the tolerances.

    Raises:
        ValueError: If the matrix is not square.
    """
    _check_square_for_symmetry(view.nrows(), view.ncols())
    var exact = atol == 0 and rtol == 0
    for i in range(view.nrows()):
        for j in range(i + 1, view.ncols()):
            ref a = view[i, j]
            ref b = view[j, i]
            if a == b:
                continue
            if exact:
                return False
            var gap = Float64((a - b).norm())
            if not (gap <= atol + rtol * Float64(b.norm())):
                return False
    return True


def issymmetric[
    T: Numeric & Comparable, origin: Origin, //
](view: MatrixView[T, origin]) raises -> Bool:
    """Returns whether a square matrix of exact numbers equals its transpose.

    `BInt`, `Decimal` and `Dec128` carry no rounding error, so the test is
    always exact and takes no tolerance.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the operand.

    Args:
        view: The square matrix or view to test.

    Returns:
        True if every `a[i, j]` equals `a[j, i]`.

    Raises:
        ValueError: If the matrix is not square.
    """
    _check_square_for_symmetry(view.nrows(), view.ncols())
    for i in range(view.nrows()):
        for j in range(i + 1, view.ncols()):
            if view[i, j] != view[j, i]:
                return False
    return True


# ===---------------------------------------------------------------------- ===#
# Norms
# ===---------------------------------------------------------------------- ===#
# The size of an ordered element is its absolute value; the size of a complex
# one is its magnitude, `sqrt(re*re + im*im)`, which is real. So the norm of a
# complex matrix is a real number, as in NumPy, and `_norm_scalar` serves both
# `Scalar` and `Complex` elements, taking the measure as a parameter.
#
# The arbitrary-precision types get their own core, `_norm_numeric`, for the
# same reason `det` has `_det_core`. A function written once for any element
# type may only use what the type's trait promises: decimo's `Numeric`
# promises `T.zero()` and `+`, which is all the sums need. But `Float64` and
# the other `Scalar` types do not conform to `Numeric`, since Mojo's traits
# are nominal and decimo cannot add a conformance to a stdlib type. So a core
# written for `Numeric` refuses a `Scalar`, a core written for `Scalar`
# refuses a `Decimal`, and the loop is written twice.


def _check_norm_ord(ord: String) raises:
    """Raises unless `ord` names a norm that `norm` computes.

    Args:
        ord: The order passed to `norm`.

    Raises:
        ValueError: If `ord` is not one of "fro", "nuc", "1", "-1", "2", "-2",
            "inf" and "-inf".
    """
    if ord in ("fro", "nuc", "1", "-1", "2", "-2", "inf", "-inf"):
        return
    raise ValueError(
        function="norm()",
        message=(
            "ord must be one of 'fro', 'nuc', '1', '-1', '2', '-2', 'inf' and"
            " '-inf', not '"
        )
        + ord
        + "'.",
    )


def _norm_singular[
    dtype: DType
](values: List[Scalar[dtype]], ord: String) raises -> Scalar[dtype]:
    """Computes a "2", "-2" or "nuc" norm from the singular values.

    Parameters:
        dtype: The dtype of the singular values.

    Args:
        values: The singular values, in descending order.
        ord: The order, one of "2", "-2" and "nuc".

    Returns:
        The largest singular value for "2", the smallest for "-2" and their
        sum for "nuc".

    Raises:
        ValueError: If the smallest is wanted and there are none. The largest
            of none and the sum of none are 0, as for the "1" and "inf" norms.
    """
    var count = len(values)
    if ord == "nuc":
        var total = Scalar[dtype](0)
        for i in range(count):
            total += values[i]
        return total
    if count == 0:
        if ord == "2":
            return Scalar[dtype](0)
        raise ValueError(
            function="norm()",
            message=(
                "ord='-2' takes the smallest singular value, and the matrix"
                " has none."
            ),
        )
    return values[0] if ord == "2" else values[count - 1]


def _norm_lanes(
    ord: String, nrows: Int, ncols: Int
) raises -> Tuple[Bool, Bool, Int, Int]:
    """Returns how a "1", "-1", "inf" or "-inf" norm walks the matrix.

    These norms sum absolute values along each column ("1", "-1") or each row
    ("inf", "-inf"), then take the largest sum or the smallest.

    Args:
        ord: The order, one of "1", "-1", "inf" and "-inf".
        nrows: The number of rows.
        ncols: The number of columns.

    Returns:
        Whether the sums run down the columns, whether the largest sum is
        wanted, the number of sums and the length of each.

    Raises:
        ValueError: If the smallest sum is wanted and there are none. The
            largest of no sums is 0, since every sum is at least 0, so "1" and
            "inf" do not raise; NumPy 2 draws the same line.
    """
    var over_columns = ord in ("1", "-1")
    var take_max = ord in ("1", "inf")
    var lanes = ncols if over_columns else nrows
    if lanes == 0 and not take_max:
        raise ValueError(
            function="norm()",
            message="ord='"
            + ord
            + "' takes the smallest sum over the "
            + ("columns" if over_columns else "rows")
            + ", and the matrix has none.",
        )
    return (over_columns, take_max, lanes, nrows if over_columns else ncols)


def _norm_scalar[
    T: Copyable & Deinitable,
    dtype: DType,
    origin: Origin,
    //,
    size: def(T) thin -> Scalar[dtype],
    squared_size: def(T) thin -> Scalar[accumulator_dtype[dtype]()],
](view: MatrixView[T, origin], ord: String) raises -> Scalar[dtype]:
    """Computes the norm named by `ord` when the result is a `Scalar`.

    Parameters:
        T: The element type: `Scalar[dtype]` or `Complex[dtype]`.
        dtype: The dtype of the result.
        origin: The origin of the operand.
        size: Returns the absolute value or magnitude of an element.
        squared_size: Returns the square of `size`, widened before squaring.

    Args:
        view: The matrix or view to measure.
        ord: The order, already checked by `_check_norm_ord`.

    Returns:
        The norm.

    Raises:
        ValueError: If `ord` is "-1" or "-inf" and there are no columns or
            rows to take the smallest sum of.
    """
    if ord == "fro":
        var acc = Scalar[accumulator_dtype[dtype]()](0)
        for i in range(view.nrows()):
            for j in range(view.ncols()):
                acc += squared_size(view[i, j])
        return sqrt(acc).cast[dtype]()

    var over_columns, take_max, lanes, lane_len = _norm_lanes(
        ord, view.nrows(), view.ncols()
    )
    var best: Scalar[dtype] = 0
    for lane in range(lanes):
        var acc = Scalar[accumulator_dtype[dtype]()](0)
        for k in range(lane_len):
            var i = k if over_columns else lane
            var j = lane if over_columns else k
            acc += size(view[i, j]).cast[accumulator_dtype[dtype]()]()
        var s = acc.cast[dtype]()
        # A NaN wins, as in NumPy and in `max` and `min`. Every comparison with
        # a NaN is false, so `s != s` is what spots one, and once `best` is a
        # NaN no later `s` can replace it.
        if lane == 0 or s != s:
            best = s
        elif best == best and (s > best if take_max else s < best):
            best = s
    return best


def _norm_numeric[
    T: Numeric & Comparable & Rootable, origin: Origin, //
](view: MatrixView[T, origin], ord: String) raises -> T:
    """Computes the norm named by `ord` over arbitrary-precision elements.

    Parameters:
        T: The element type.
        origin: The origin of the operand.

    Args:
        view: The matrix or view to measure.
        ord: The order, already checked by `_check_norm_ord`.

    Returns:
        The norm.

    Raises:
        ValueError: If `ord` is "-1" or "-inf" and there are no columns or
            rows to take the smallest sum of.
    """
    if ord == "fro":
        var acc = T.zero()
        for i in range(view.nrows()):
            for j in range(view.ncols()):
                acc = acc + view[i, j] * view[i, j]
        return acc.sqrt()

    var over_columns, take_max, lanes, lane_len = _norm_lanes(
        ord, view.nrows(), view.ncols()
    )
    var best = T.zero()
    for lane in range(lanes):
        var s = T.zero()
        for k in range(lane_len):
            var i = k if over_columns else lane
            var j = lane if over_columns else k
            ref x = view[i, j]
            s = s - x if x < T.zero() else s + x
        if lane == 0 or (s > best if take_max else s < best):
            best = s^
    return best^


def _abs_scalar[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:
    """Returns `|x|`.

    Parameters:
        dtype: The dtype of the element.

    Args:
        x: The element.

    Returns:
        The absolute value.
    """
    return abs(x)


def _square_scalar[
    dtype: DType
](x: Scalar[dtype]) -> Scalar[accumulator_dtype[dtype]()]:
    """Returns `x * x`, computed in the wider dtype.

    Parameters:
        dtype: The dtype of the element.

    Args:
        x: The element.

    Returns:
        The square.
    """
    var wide = x.cast[accumulator_dtype[dtype]()]()
    return wide * wide


def _abs_complex[d: DType](z: Complex[d]) -> Scalar[d]:
    """Returns the magnitude of a complex element.

    Parameters:
        d: The component dtype.

    Args:
        z: The element.

    Returns:
        `sqrt(re*re + im*im)`.
    """
    return z.norm()


def _square_complex[d: DType](z: Complex[d]) -> Scalar[accumulator_dtype[d]()]:
    """Returns the squared magnitude, computed in the wider dtype.

    Parameters:
        d: The component dtype.

    Args:
        z: The element.

    Returns:
        `re*re + im*im`.
    """
    return _square_scalar(z.re()) + _square_scalar(z.im())


def norm[
    dtype: DType, origin: Origin, //
](
    view: MatrixView[Scalar[dtype], origin], ord: String = "fro"
) raises -> Scalar[dtype]:
    """Computes a matrix norm.

    `ord` names the norm, as NumPy's `numpy.linalg.norm` does for a 2-D array,
    but as a string:

    - "fro" (the default): the Frobenius norm, `sqrt(sum(|a_ij|^2))`.
    - "1": the largest column sum of absolute values.
    - "-1": the smallest column sum of absolute values.
    - "inf": the largest row sum of absolute values.
    - "-inf": the smallest row sum of absolute values.

    - "2": the largest singular value, the spectral norm.
    - "-2": the smallest singular value.
    - "nuc": the nuclear norm, the sum of the singular values.

    For an `n x 1` matrix (a column vector) these are the vector norms: "fro"
    and "2" are the Euclidean length, "1" the sum of absolute values and "inf"
    the largest absolute value.

    "2", "-2" and "nuc" call `svd`, so they cost far more than the others.

    If the matrix holds a NaN, the result is NaN.

    Parameters:
        dtype: The dtype of the matrix elements.
        origin: The origin of the operand.

    Args:
        view: The matrix or view to measure.
        ord: The norm to compute.

    Returns:
        The norm, of the same type as the elements.

    Raises:
        ValueError: If `ord` is not one of the names above, if `ord` is
            "fro", "2", "-2" or "nuc" and the dtype is not floating-point (the
            square root would truncate), if `ord` is "-1", "-2" or "-inf" and
            the matrix has no columns or rows, or if `ord` is "2", "-2" or
            "nuc" and the matrix holds an infinity or `svd` does not converge.
    """
    comptime assert dtype != DType.bool, "A boolean matrix has no norm."
    _check_norm_ord(ord)
    comptime if not dtype.is_floating_point():
        if ord in ("fro", "2", "-2", "nuc"):
            raise ValueError(
                function="norm()",
                message="ord='"
                + ord
                + "' needs a floating-point element type: an integer square"
                " root truncates. Convert first, e.g."
                " `m.astype[Float64]()`.",
            )
    else:
        if ord in ("2", "-2", "nuc"):
            for i in range(view.nrows()):
                for j in range(view.ncols()):
                    if view[i, j] != view[i, j]:
                        return view[i, j]
            var usv = svd(view, full_matrices=False)
            return _norm_singular[dtype](usv[1], ord)
    return _norm_scalar[
        size=_abs_scalar[dtype], squared_size=_square_scalar[dtype]
    ](view, ord)


def norm[
    T: Numeric & Comparable & Rootable, origin: Origin, //
](view: MatrixView[T, origin], ord: String = "fro") raises -> T:
    """Computes a matrix norm over arbitrary-precision elements.

    `ord` is as in the floating-point overload. The "1", "-1", "inf" and
    "-inf" norms are sums and comparisons, so over `BInt`, `Decimal` and
    `Dec128` they are exact.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the operand.

    Args:
        view: The matrix or view to measure.
        ord: The norm to compute.

    Returns:
        The norm, of the same type as the elements.

    Raises:
        ValueError: If `ord` is not one of the names the floating-point
            overload lists, if `ord` is "fro" and the elements are `BInt`
            (its square root truncates), if `ord` is "2", "-2" or "nuc"
            (`svd` is defined over floating-point and complex elements
            only), or if `ord` is "-1" or "-inf" and the matrix has no
            columns or rows.
    """
    _check_norm_ord(ord)
    if ord in ("2", "-2", "nuc"):
        raise ValueError(
            function="norm()",
            message="ord='"
            + ord
            + "' needs the singular values, and `svd` is defined over"
            " floating-point and complex elements only.",
        )
    comptime if T == BigInt:
        if ord == "fro":
            raise ValueError(
                function="norm()",
                message=(
                    "ord='fro' is not defined over `BInt`: its square root"
                    " truncates. Build the matrix over `Decimal` instead."
                ),
            )
    return _norm_numeric(view, ord)


def norm[
    d: DType, origin: Origin, //
](view: MatrixView[Complex[d], origin], ord: String = "fro") raises -> Scalar[
    d
]:
    """Computes a matrix norm over complex elements.

    `ord` is as in the floating-point overload, with the magnitude of each
    element in place of its absolute value. The norm is a real number.

    Parameters:
        d: The component dtype of the matrix elements.
        origin: The origin of the operand.

    Args:
        view: The matrix or view to measure.
        ord: The norm to compute.

    Returns:
        The norm, a real number of the component dtype.

    Raises:
        ValueError: If `ord` is not one of the names the floating-point
            overload lists, if `ord` is "-1", "-2" or "-inf" and the matrix
            has no columns or rows, or if `ord` is "2", "-2" or "nuc" and the
            matrix holds an infinity or `svd` does not converge.
    """
    _check_norm_ord(ord)
    if ord in ("2", "-2", "nuc"):
        for i in range(view.nrows()):
            for j in range(view.ncols()):
                var size = _abs_complex[d](view[i, j])
                if size != size:
                    return size
        var usv = svd(view, full_matrices=False)
        return _norm_singular[d](usv[1], ord)
    return _norm_scalar[size=_abs_complex[d], squared_size=_square_complex[d]](
        view, ord
    )


# ===---------------------------------------------------------------------- ===#
# Routines on the singular values
# ===---------------------------------------------------------------------- ===#
# `cond` and `matrix_rank` read the singular values that `svd` returns, and
# `pinv` puts the factors back together with the singular values inverted.
# Like `svd`, they are defined over floating-point and complex elements only.


def _machine_epsilon[dtype: DType]() -> Scalar[dtype]:
    """Returns the gap between 1 and the next floating-point number.

    This is `2^-p` for a `p`-bit fraction: NumPy's `finfo(dtype).eps` and
    LAPACK's `dlamch('P')`.

    Parameters:
        dtype: The floating-point dtype.

    Returns:
        The machine epsilon of `dtype`.
    """
    comptime epsilon = Scalar[dtype](1) / Scalar[dtype](
        1 << FPUtils[dtype].mantissa_width()
    )
    return epsilon


def _cond_from_singular[
    dtype: DType
](values: List[Scalar[dtype]]) raises -> Scalar[dtype]:
    """Computes the 2-norm condition number from the singular values.

    Parameters:
        dtype: The dtype of the singular values.

    Args:
        values: The singular values, in descending order.

    Returns:
        The largest singular value over the smallest, or infinity if the
        smallest is zero.

    Raises:
        ValueError: If there are no singular values.
    """
    var count = len(values)
    if count == 0:
        raise ValueError(
            function="cond()",
            message="The condition number of an empty matrix is not defined.",
        )
    var smallest = values[count - 1]
    if smallest == 0:
        return inf[dtype]()
    return values[0] / smallest


def cond[
    dtype: DType, origin: Origin, //
](view: MatrixView[Scalar[dtype], origin]) raises -> Scalar[dtype]:
    """Computes the condition number of a matrix in the 2-norm.

    This is the largest singular value over the smallest, as
    `numpy.linalg.cond` gives by default. It is 1 for an orthogonal matrix,
    large for a matrix that is close to singular, and infinity when the
    smallest singular value is exactly zero. A matrix that is singular on
    paper often has a smallest singular value of rounding size, and then a
    condition number of about `1 / eps` or more. The matrix need not be square.

    As a rule of thumb, solving `A x = b` loses about `log10(cond(A))`
    decimal digits.

    If the matrix holds a NaN, the result is NaN.

    Parameters:
        dtype: The dtype of the matrix elements. Must be floating-point.
        origin: The origin of the operand.

    Args:
        view: The matrix or view to measure.

    Returns:
        The condition number, of the same type as the elements.

    Raises:
        ValueError: If the matrix is empty or holds an infinity, or if `svd`
            does not converge.
    """
    comptime assert dtype.is_floating_point(), (
        "cond needs a floating-point element type: it calls svd. Convert"
        " first, e.g. `m.astype[Float64]()`."
    )
    for i in range(view.nrows()):
        for j in range(view.ncols()):
            if view[i, j] != view[i, j]:
                return view[i, j]
    var usv = svd(view, full_matrices=False)
    return _cond_from_singular[dtype](usv[1])


def cond[
    d: DType, origin: Origin, //
](view: MatrixView[Complex[d], origin]) raises -> Scalar[d]:
    """Computes the condition number of a complex matrix in the 2-norm.

    It is defined as in the floating-point overload and is a real number.

    Parameters:
        d: The component dtype of the matrix elements.
        origin: The origin of the operand.

    Args:
        view: The matrix or view to measure.

    Returns:
        The condition number, a real number of the component dtype.

    Raises:
        ValueError: If the matrix is empty or holds an infinity, or if `svd`
            does not converge.
    """
    for i in range(view.nrows()):
        for j in range(view.ncols()):
            var size = _abs_complex[d](view[i, j])
            if size != size:
                return size
    var usv = svd(view, full_matrices=False)
    return _cond_from_singular[d](usv[1])


def _rank_from_singular[
    dtype: DType
](
    values: List[Scalar[dtype]],
    tol: Optional[Scalar[dtype]],
    larger_dimension: Int,
) -> Int:
    """Counts the singular values above a threshold.

    Parameters:
        dtype: The dtype of the singular values.

    Args:
        values: The singular values, in descending order.
        tol: The threshold, or `None` for the default.
        larger_dimension: The larger of the numbers of rows and columns.

    Returns:
        The number of singular values greater than `tol`. The default `tol`
        is the largest singular value times `larger_dimension` times the
        machine epsilon, as in `numpy.linalg.matrix_rank`.
    """
    var count = len(values)
    if count == 0:
        return 0
    # The two small factors first: `values[0] * larger_dimension` can
    # overflow.
    var threshold = values[0] * (
        Scalar[dtype](larger_dimension) * _machine_epsilon[dtype]()
    )
    if tol:
        threshold = tol.value()
    var rank = 0
    for i in range(count):
        if values[i] > threshold:
            rank += 1
    return rank


def matrix_rank[
    dtype: DType, origin: Origin, //
](
    view: MatrixView[Scalar[dtype], origin],
    *,
    tol: Optional[Scalar[dtype]] = None,
) raises -> Int:
    """Computes the rank of a matrix from its singular values.

    The rank is the number of singular values greater than `tol`. By
    default `tol` is `S[0] * max(m, n) * eps`, where `S[0]` is the largest
    singular value and `eps` the machine epsilon of the dtype, as in
    `numpy.linalg.matrix_rank`. A singular value below that cannot be told
    from rounding error.

    An empty matrix has rank 0.

    Parameters:
        dtype: The dtype of the matrix elements. Must be floating-point.
        origin: The origin of the operand.

    Args:
        view: The matrix or view to measure.
        tol: The threshold below which a singular value counts as zero.

    Returns:
        The rank, between 0 and `min(m, n)`.

    Raises:
        ValueError: If the matrix holds a NaN or an infinity, or if `svd`
            does not converge.
    """
    comptime assert dtype.is_floating_point(), (
        "matrix_rank needs a floating-point element type: it calls svd."
        " Convert first, e.g. `m.astype[Float64]()`."
    )
    var usv = svd(view, full_matrices=False)
    return _rank_from_singular[dtype](
        usv[1], tol, max(view.nrows(), view.ncols())
    )


def matrix_rank[
    d: DType, origin: Origin, //
](
    view: MatrixView[Complex[d], origin],
    *,
    tol: Optional[Scalar[d]] = None,
) raises -> Int:
    """Computes the rank of a complex matrix from its singular values.

    It is defined as in the floating-point overload; `tol` is a real number.

    Parameters:
        d: The component dtype of the matrix elements.
        origin: The origin of the operand.

    Args:
        view: The matrix or view to measure.
        tol: The threshold below which a singular value counts as zero.

    Returns:
        The rank, between 0 and `min(m, n)`.

    Raises:
        ValueError: If the matrix holds a NaN or an infinity, or if `svd`
            does not converge.
    """
    var usv = svd(view, full_matrices=False)
    return _rank_from_singular[d](usv[1], tol, max(view.nrows(), view.ncols()))


def _pinv_cutoff[
    dtype: DType
](
    values: List[Scalar[dtype]],
    rcond: Optional[Scalar[dtype]],
    larger_dimension: Int,
) -> Scalar[dtype]:
    """Returns the size a singular value must exceed for `pinv` to invert it.

    Parameters:
        dtype: The dtype of the singular values.

    Args:
        values: The singular values, in descending order.
        rcond: The cutoff relative to the largest singular value, or `None`
            for the default, `larger_dimension` times the machine epsilon.
        larger_dimension: The larger of the numbers of rows and columns.

    Returns:
        `rcond` times the largest singular value, or 0 if there are none.
    """
    if len(values) == 0:
        return Scalar[dtype](0)
    var relative = Scalar[dtype](larger_dimension) * _machine_epsilon[dtype]()
    if rcond:
        relative = rcond.value()
    return relative * values[0]


def pinv[
    dtype: DType, origin: Origin, //
](
    view: MatrixView[Scalar[dtype], origin],
    *,
    rcond: Optional[Scalar[dtype]] = None,
) raises -> Matrix[Scalar[dtype]]:
    """Computes the Moore-Penrose pseudo-inverse of a matrix.

    For `A = U diag(S) Vh` the pseudo-inverse is `V diag(1 / S) U^T`, with
    the reciprocal of a negligible singular value replaced by zero. It is
    `inv(A)` for an invertible matrix, and `pinv(A) @ b` is the
    least-squares solution of `A x = b` of the smallest length, which exists
    for any shape and any rank.

    A singular value is negligible if it is not greater than `rcond` times
    the largest one. By default `rcond` is `max(m, n) * eps`, with `eps` the
    machine epsilon of the dtype, as `numpy.linalg.pinv(a, rtol=None)` uses
    and as `matrix_rank` does. NumPy's own default is the fixed `1e-15`.

    Parameters:
        dtype: The dtype of the matrix elements. Must be floating-point.
        origin: The origin of the operand.

    Args:
        view: The `m x n` matrix or view to invert.
        rcond: The cutoff for small singular values, relative to the
            largest.

    Returns:
        The `n x m` pseudo-inverse, a new row-major matrix.

    Raises:
        ValueError: If the matrix holds a NaN or an infinity, or if `svd`
            does not converge.
    """
    comptime assert dtype.is_floating_point(), (
        "pinv needs a floating-point element type: it calls svd. Convert"
        " first, e.g. `m.astype[Float64]()`."
    )
    var m = view.nrows()
    var n = view.ncols()
    var usv = svd(view, full_matrices=False)
    ref u = usv[0]
    ref singular = usv[1]
    ref vh = usv[2]
    var cutoff = _pinv_cutoff[dtype](singular, rcond, max(m, n))
    var data = List[Scalar[dtype]](length=n * m, fill=0)
    for k in range(len(singular)):
        if singular[k] > cutoff:
            var reciprocal = Scalar[dtype](1) / singular[k]
            for i in range(n):
                var scaled = vh[k, i] * reciprocal
                for j in range(m):
                    data[i * m + j] += scaled * u[j, k]
    return Matrix[Scalar[dtype]](
        buffer=data^, nrows=n, ncols=m, row_stride=m, col_stride=1
    )


def pinv[
    d: DType, origin: Origin, //
](
    view: MatrixView[Complex[d], origin],
    *,
    rcond: Optional[Scalar[d]] = None,
) raises -> Matrix[Complex[d]]:
    """Computes the Moore-Penrose pseudo-inverse of a complex matrix.

    It is defined as in the floating-point overload, with the conjugate
    transposes of `U` and `Vh`: `V diag(1 / S) U^H`. `rcond` is a real number.

    Parameters:
        d: The component dtype of the matrix elements.
        origin: The origin of the operand.

    Args:
        view: The `m x n` matrix or view to invert.
        rcond: The cutoff for small singular values, relative to the
            largest.

    Returns:
        The `n x m` pseudo-inverse, a new row-major matrix.

    Raises:
        ValueError: If the matrix holds a NaN or an infinity, or if `svd`
            does not converge.
    """
    var m = view.nrows()
    var n = view.ncols()
    var usv = svd(view, full_matrices=False)
    ref u = usv[0]
    ref singular = usv[1]
    ref vh = usv[2]
    var cutoff = _pinv_cutoff[d](singular, rcond, max(m, n))
    var data = List[Complex[d]](length=n * m, fill=Complex[d](0))
    for k in range(len(singular)):
        if singular[k] > cutoff:
            var reciprocal = Complex[d](Scalar[d](1) / singular[k])
            for i in range(n):
                var scaled = vh[k, i].conj() * reciprocal
                for j in range(m):
                    data[i * m + j] = data[i * m + j] + scaled * u[j, k].conj()
    return Matrix[Complex[d]](
        buffer=data^, nrows=n, ncols=m, row_stride=m, col_stride=1
    )
