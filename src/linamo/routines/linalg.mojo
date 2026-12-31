"""
Defines linear algebra routines for matrices.
"""

from std.math import inf, isfinite, sqrt
from std.utils.numerics import FPUtils, max_finite

from decimo import BigInt, Numeric, Rootable

from linamo.errors import ValueError
import linamo.routines.math

from linamo.routines.functional import accumulator_dtype, sum_squares
from linamo.traits.conjugable import Conjugable, HasMagnitude
from linamo.types.complex import Complex
from linamo.types.matrix import Matrix
from linamo.types.matrix_view import MatrixView
from linamo.utils.element import dtype_of
from linamo.utils.kernels import add_scaled, at, dot, rotate

# ===---------------------------------------------------------------------- ===#
# Transpose
# ===---------------------------------------------------------------------- ===#


def transpose[
    T: Copyable & Deinitable, //
](a: MatrixView[T, _]) raises Never -> Matrix[T]:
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

    Args:
        a: The matrix or view to transpose.

    Returns:
        A new C-contiguous matrix with the rows and columns exchanged.
    """
    var nrows = a.ncols()  # transposed
    var ncols = a.nrows()  # transposed
    var data = List[T](capacity=nrows * ncols)
    for i in range(nrows):
        for j in range(ncols):
            data.append(a[j, i].copy())
    return Matrix[T](data^, nrows, ncols)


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
# element type: an algorithm written with `conj_transpose` is correct over both.


def conj_transpose[
    T: Copyable & Deinitable, //
](a: MatrixView[T, _]) raises Never -> Matrix[T]:
    """Returns the conjugate transpose of a matrix view.

    Element `[i, j]` of the result is the conjugate of element `[j, i]` of the
    input. A type without a conjugate of its own is its own conjugate, and
    gives the plain transpose.

    Parameters:
        T: The type of the matrix elements.

    Args:
        a: The matrix or view to transpose.

    Returns:
        A new C-contiguous matrix, transposed and conjugated.
    """
    var nrows = a.ncols()  # transposed
    var ncols = a.nrows()  # transposed
    var data = List[T](capacity=nrows * ncols)
    for i in range(nrows):
        for j in range(ncols):
            comptime if conforms_to(T, Conjugable):
                data.append(a[j, i].conj())
            else:
                data.append(a[j, i].copy())
    return Matrix[T](data^, nrows, ncols)


def trace[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _]) raises -> Scalar[dtype]:
    """Computes the trace, the sum of the diagonal elements.

    Args:
        a: A square matrix or view.

    Returns:
        The trace.

    Raises:
        ValueError: If the matrix is not square.
    """
    _check_square(a, "trace()")
    var result: Scalar[dtype] = 0
    for i in range(a.nrows()):
        result += a[i, i]
    return result


def trace[T: Numeric, //](a: MatrixView[T, _]) raises -> T:
    """Computes the trace (sum of diagonal elements) of a square matrix view.

    Parameters:
        T: The type of the matrix elements.

    Args:
        a: The matrix or view to reduce. Must be square.

    Raises:
        ValueError: If the matrix is not square.

    Returns:
        The sum of the diagonal elements.
    """
    _check_square(a, "trace()")
    var acc = T.zero()
    for i in range(a.nrows()):
        acc = acc + a[i, i]
    return acc^


# ===---------------------------------------------------------------------- ===#
# Elimination
# ===---------------------------------------------------------------------- ===#
# `lu`, `det`, `solve`, `inv` and `matrix_power` are written once, for every
# element type that divides. A trait bound cannot say which those are: `Scalar`
# belongs to the standard library and does not conform to decimo's `Numeric`.
# The operations below choose between the two instead.


def _divides[T: AnyType]() -> Bool:
    """Whether `/` gives the quotient, rather than truncating it."""
    comptime if conforms_to(T, Numeric):
        return T != BigInt
    else:
        return dtype_of[T]().is_floating_point()


def _zero[T: Copyable & Deinitable]() -> T:
    comptime if conforms_to(T, Numeric):
        return T.zero()
    else:
        return rebind[T](Scalar[dtype_of[T]()](0)).copy()


def _one[T: Copyable & Deinitable]() -> T:
    comptime if conforms_to(T, Numeric):
        return T.one()
    else:
        return rebind[T](Scalar[dtype_of[T]()](1)).copy()


@always_inline
def _mul[T: Copyable & Deinitable, //](a: T, b: T) raises -> T:
    comptime if conforms_to(T, Numeric):
        return a * b
    else:
        comptime S = Scalar[dtype_of[T]()]
        return rebind[T](rebind[S](a) * rebind[S](b)).copy()


@always_inline
def _div[T: Copyable & Deinitable, //](a: T, b: T) raises -> T:
    comptime if conforms_to(T, Numeric):
        return a / b
    else:
        comptime S = Scalar[dtype_of[T]()]
        return rebind[T](rebind[S](a) / rebind[S](b)).copy()


@always_inline
def _neg[T: Copyable & Deinitable, //](a: T) raises -> T:
    comptime if conforms_to(T, Numeric):
        return -a
    else:
        return rebind[T](-rebind[Scalar[dtype_of[T]()]](a)).copy()


@always_inline
def _larger[T: Copyable & Deinitable, //](a: T, b: T) raises -> Bool:
    """Returns whether `|a| > |b|`, which chooses the pivot. A NaN in `a` wins,
    so that it reaches the result instead of being skipped."""
    comptime if conforms_to(T, HasMagnitude):
        return a.larger_than(b)
    elif conforms_to(T, Numeric) and conforms_to(T, Comparable):
        var abs_a = -a if a < T.zero() else a.copy()
        var abs_b = -b if b < T.zero() else b.copy()
        return abs_b < abs_a
    else:
        comptime S = Scalar[dtype_of[T]()]
        ref x = rebind[S](a)
        return abs(x) > abs(rebind[S](b)) or x != x


@always_inline
def _is_zero[T: Copyable & Deinitable, //](a: T) -> Bool:
    comptime if conforms_to(T, Numeric) and conforms_to(T, Equatable):
        return a == T.zero()
    else:
        return rebind[Scalar[dtype_of[T]()]](a) == 0


def _subtract_scaled[
    T: Copyable & Deinitable, //
](mut a: List[T], y: Int, factor: T, x: Int, n: Int) raises:
    """Subtracts `factor` times the `n` elements of `a` from index `x` on from
    the `n` elements from index `y` on."""
    comptime if conforms_to(T, Numeric):
        for i in range(n):
            a[y + i] = a[y + i] - factor * a[x + i]
    else:
        comptime S = Scalar[dtype_of[T]()]
        ref buffer = rebind[List[S]](a)
        add_scaled(at(buffer, y), -rebind[S](factor), at(buffer, x), n)


def _matmul[
    T: Copyable & Deinitable, //
](a: MatrixView[T, _], b: MatrixView[T, _]) raises -> Matrix[T]:
    comptime if conforms_to(T, Numeric):
        return linamo.routines.math.matmul(a, b)
    else:
        comptime d = dtype_of[T]()
        return rebind[Matrix[T]](
            linamo.routines.math.matmul(
                rebind[MatrixView[Scalar[d], a.origin]](a),
                rebind[MatrixView[Scalar[d], b.origin]](b),
            )
        ).copy()


comptime _DIVIDES = (
    "This routine divides, and integer division truncates. Convert the matrix"
    " first: `a.astype[Float64]()` for an integer dtype, a `Decimal` matrix for"
    " `BInt`."
)


def _check_divides[T: AnyType]():
    """Refuses integers in a routine that divides."""
    comptime assert _divides[T](), _DIVIDES


def _check_square(a: MatrixView, function: String) raises:
    """Raises unless the matrix is square."""
    if a.nrows() != a.ncols():
        raise ValueError(
            function=function,
            message=String(
                "The matrix must be square, but it is ",
                a.nrows(),
                "x",
                a.ncols(),
                ".",
            ),
        )


def _identity[T: Copyable & Deinitable](n: Int) -> Matrix[T]:
    """Returns the `n x n` identity matrix."""
    var data = List[T](length=n * n, fill=_zero[T]())
    for i in range(n):
        data[i * n + i] = _one[T]()
    return Matrix[T](data^, n, n)


def _lu_core[
    T: Copyable & Deinitable, *, with_l: Bool = True
](a: MatrixView[T, _]) raises -> Tuple[Matrix[T], Matrix[T], List[Int]]:
    """Computes `lu`. L is an empty matrix unless `with_l`."""
    _check_divides[T]()
    _check_square(a, "lu()")
    var n = a.nrows()
    var u = a.to_matrix()._data.copy()
    var l = _identity[T](n if with_l else 0)
    var piv = List[Int](capacity=n)
    for i in range(n):
        piv.append(i)

    for k in range(n):
        # The pivot is the largest entry of column k on or below the diagonal.
        var pivot_row = k
        var pivot = u[k * n + k].copy()
        for i in range(k + 1, n):
            if _larger(u[i * n + k], pivot):
                pivot = u[i * n + k].copy()
                pivot_row = i
        if pivot_row != k:
            for j in range(k, n):
                u.swap_elements(k * n + j, pivot_row * n + j)
            comptime if with_l:
                for j in range(k):
                    l._data.swap_elements(k * n + j, pivot_row * n + j)
            piv.swap_elements(k, pivot_row)

        # A zero pivot leaves nothing to eliminate. It stays on the diagonal of
        # U and marks the matrix as singular.
        if _is_zero(pivot):
            continue
        for i in range(k + 1, n):
            var factor = _div(u[i * n + k], pivot)
            _subtract_scaled(u, i * n + k + 1, factor, k * n + k + 1, n - k - 1)
            u[i * n + k] = _zero[T]()
            comptime if with_l:
                l._data[i * n + k] = factor^

    var U = Matrix[T](u^, n, n)
    return (l^, U^, piv^)


def lu[
    T: Copyable & Deinitable, //
](a: MatrixView[T, _]) raises -> Tuple[Matrix[T], Matrix[T], List[Int]]:
    """Computes the LU decomposition with partial pivoting: PA = LU.

    P is a list of row indices, not a matrix: row `i` of PA is row `P[i]` of
    A. This differs from `scipy.linalg.lu`, which returns a permutation matrix
    and factors A = PLU. At each step the pivot is the entry of largest
    absolute value on or below the diagonal of the current column, and a tie
    keeps the upper row.

    A singular matrix decomposes without complaint and leaves a zero on the
    diagonal of U, which is what lets `det` report zero for it. The routines
    that go on to divide by that diagonal are the ones that raise.

    Parameters:
        T: The type of the matrix elements: floating-point, decimal or complex.

    Args:
        a: The square matrix or view to decompose.

    Returns:
        The triple `(L, U, P)`: L is unit lower-triangular, U is
        upper-triangular, both are new `n x n` matrices in row-major order,
        and P is the row permutation described above.

    Raises:
        ValueError: If the matrix is not square.
    """
    return _lu_core[T](a)


def cholesky[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _]) raises -> Matrix[Scalar[dtype]]:
    """Computes the Cholesky decomposition: A = L L^T.

    The input must be a symmetric positive-definite matrix view. The result is
    a lower-triangular matrix L such that A = L @ L^T.

    Args:
        a: A symmetric positive-definite matrix or view. Only its lower
            triangle is read.

    Returns:
        The lower-triangular factor L.

    Raises:
        ValueError: If the matrix is not square or not positive definite.
    """
    _check_divides[Scalar[dtype]]()
    _check_square(a, "cholesky()")
    var n = a.nrows()
    var l_data = List[Scalar[dtype]](length=n * n, fill=0)

    for i in range(n):
        for j in range(i + 1):
            var s = dot(at(l_data, i * n), at(l_data, j * n), j)

            if i == j:
                var diag_val = a[i, i] - s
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
                l_data[i * n + j] = (a[i, j] - s) / l_data[j * n + j]

    return Matrix[Scalar[dtype]](l_data^, n, n)


def cholesky[
    d: DType, //
](a: MatrixView[Complex[d], _]) raises -> Matrix[Complex[d]]:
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

    Args:
        a: The Hermitian positive-definite matrix or view to factor.

    Returns:
        The lower triangular factor L.

    Raises:
        ValueError: If the matrix is not square, or not positive-definite.
    """
    _check_square(a, "cholesky()")
    var n = a.nrows()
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
                var diag = a[i, i] - s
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
                l_data[i * n + j] = (a[i, j] - s) / l_data[j * n + j]

    return Matrix[Complex[d]](l_data^, n, n)


# ===---------------------------------------------------------------------- ===#
# Householder reflections
# ===---------------------------------------------------------------------- ===#
# `qr` and `lstsq` both make A upper triangular by reflections, and send a second
# matrix C through the same ones. With C the identity the result is Q^H, which
# is what `qr` needs; with C = b it is Q^H b, which is all that `lstsq` needs. Q
# itself has as many rows and columns as A has rows, so `lstsq` never builds it.


def _reflect[
    dtype: DType, //
](mut r: Matrix[Scalar[dtype]], mut c: Matrix[Scalar[dtype]]):
    """Makes `r` upper triangular and applies the same reflections to `c`.

    Both must be row-major and have the same number of rows, and `r` no more
    columns than rows.
    """
    var m = r.nrows()
    var n = r.ncols()
    var v = List[Scalar[dtype]](length=m, fill=0)
    var product = List[Scalar[dtype]](length=max(n, c.ncols()), fill=0)
    for k in range(n):
        # The column is divided by its largest entry first, so that the squares
        # neither overflow nor underflow. The reflection does not depend on the
        # length of v.
        var largest: Scalar[dtype] = 0
        for i in range(k, m):
            v[i] = r._data[i * n + k]
            if abs(v[i]) > largest or v[i] != v[i]:
                largest = abs(v[i])
        if largest == 0:
            continue  # The column is already zero.
        for i in range(k, m):
            v[i] /= largest
        var length = sqrt(dot(at(v, k), at(v, k), m - k))
        # The sign that avoids cancellation.
        v[k] += length if v[k] >= 0 else -length
        var tau = 2 / dot(at(v, k), at(v, k), m - k)
        _apply_reflection(r, v, product, tau, k, first_col=k)
        _apply_reflection(c, v, product, tau, k, first_col=0)
        for i in range(k + 1, m):
            r._data[i * n + k] = 0  # Zero by construction, up to rounding.


def _apply_reflection[
    dtype: DType, //
](
    mut a: Matrix[Scalar[dtype]],
    mut v: List[Scalar[dtype]],
    mut product: List[Scalar[dtype]],
    tau: Scalar[dtype],
    first_row: Int,
    *,
    first_col: Int,
):
    """Subtracts `v (tau v^T a)` from the columns of `a` from `first_col` on.

    `product` is working memory. Multiplying by `tau` first keeps the sums near
    the size of a column. `v^T a` alone can overflow although the result fits.
    """
    var n = a.ncols()
    var width = n - first_col
    for j in range(width):
        product[j] = 0
    for i in range(first_row, a.nrows()):
        add_scaled(
            at(product, 0), tau * v[i], at(a._data, i * n + first_col), width
        )
    for i in range(first_row, a.nrows()):
        add_scaled(at(a._data, i * n + first_col), -v[i], at(product, 0), width)


def _reflect[
    d: DType, //
](mut r: Matrix[Complex[d]], mut c: Matrix[Complex[d]]) raises:
    """Does the same for a complex matrix, with `v^H` in place of `v^T`."""
    var m = r.nrows()
    var n = r.ncols()
    var v = List[Complex[d]](length=m, fill=Complex[d].zero())
    var product = List[Complex[d]](
        length=max(n, c.ncols()), fill=Complex[d].zero()
    )
    for k in range(n):
        var largest = Scalar[d](0)
        for i in range(k, m):
            v[i] = r._data[i * n + k].copy()
            var size = v[i].norm()
            if size > largest or size != size:
                largest = size
        if largest == 0:
            continue  # The column is already zero.
        var sigma = Scalar[d](0)
        for i in range(k, m):
            v[i] = v[i] / Complex[d](largest)
            sigma += v[i].squared_norm()

        # Over the reals the sign of the reflection keeps `v[k]` from
        # cancelling. The complex counterpart of a sign is a phase: `z / |z|`
        # points the same way as `z`.
        var size = v[k].norm()
        var phase = Complex[d].one()
        if size != 0:
            phase = Complex[d](v[k].re() / size, v[k].im() / size)
        v[k] = v[k] + phase * Complex[d](sqrt(sigma))
        var squares = Scalar[d](0)
        for i in range(k, m):
            squares += v[i].squared_norm()
        var tau = Complex[d](2 / squares)
        _apply_reflection(r, v, product, tau, k, first_col=k)
        _apply_reflection(c, v, product, tau, k, first_col=0)
        for i in range(k + 1, m):
            r._data[i * n + k] = Complex[d].zero()


def _apply_reflection[
    d: DType, //
](
    mut a: Matrix[Complex[d]],
    v: List[Complex[d]],
    mut product: List[Complex[d]],
    tau: Complex[d],
    first_row: Int,
    *,
    first_col: Int,
) raises:
    """Subtracts `v (tau v^H a)` from the columns of `a` from `first_col` on."""
    var n = a.ncols()
    for j in range(first_col, n):
        product[j] = Complex[d].zero()
    for i in range(first_row, a.nrows()):
        var factor = tau * v[i].conj()
        for j in range(first_col, n):
            product[j] = product[j] + factor * a._data[i * n + j]
    for i in range(first_row, a.nrows()):
        for j in range(first_col, n):
            a._data[i * n + j] = a._data[i * n + j] - v[i] * product[j]


def qr[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _]) raises -> Tuple[
    Matrix[Scalar[dtype]], Matrix[Scalar[dtype]]
]:
    """Computes the QR decomposition: A = Q R (Householder reflections).

    Works for any m x n matrix view with m >= n.

    Args:
        a: The matrix or view to decompose.

    Returns:
        The pair `(Q, R)`: an orthogonal m x m matrix and an upper-triangular
        m x n matrix.

    Raises:
        ValueError: If the matrix has fewer rows than columns.
    """
    _check_divides[Scalar[dtype]]()
    var m = a.nrows()
    var n = a.ncols()
    if m < n:
        raise ValueError(
            function="qr()",
            message="QR decomposition requires nrows >= ncols.",
        )

    var r = a.to_matrix()
    var qt = _identity[Scalar[dtype]](m)
    _reflect(r, qt)
    return (transpose(qt), r^)


def qr[
    d: DType, //
](a: MatrixView[Complex[d], _]) raises -> Tuple[
    Matrix[Complex[d]], Matrix[Complex[d]]
]:
    """Computes the QR decomposition of a complex matrix: A = Q R.

    Q is unitary --- `conj_transpose(Q) @ Q` is the identity, which is what
    "orthogonal" becomes over the complex field --- and R is upper triangular.
    Works for any m x n view with m >= n.

    Parameters:
        d: The component dtype of the matrix elements.

    Args:
        a: The matrix or view to factor.

    Returns:
        The pair `(Q, R)`.

    Raises:
        ValueError: If the matrix has fewer rows than columns.
    """
    var m = a.nrows()
    var n = a.ncols()
    if m < n:
        raise ValueError(
            function="qr()",
            message="QR decomposition requires nrows >= ncols.",
        )

    var r = a.to_matrix()
    var qh = _identity[Complex[d]](m)
    _reflect(r, qh)
    return (conj_transpose(qh), r^)


def _det_bareiss[
    T: Numeric & Equatable, //
](view: MatrixView[T, _]) raises -> T:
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
                a._data.swap_elements(k * n + j, p * n + j)
            negate = not negate
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                a[i, j] = (a[k, k] * a[i, j] - a[i, k] * a[k, j]) / previous
        previous = a[k, k].copy()
    return -previous if negate else previous^


def _next_factor[
    T: Copyable & Deinitable, //
](U: Matrix[T], start: Int, *, small: Bool) raises -> Int:
    """Returns the next index from `start` on whose diagonal entry is below 1 in
    size, or is not, and `n` if there is none."""
    var n = U.nrows()
    for i in range(start, n):
        if _larger(_one[T](), U._data[i * n + i]) == small:
            return i
    return n


def _det_core[T: Copyable & Deinitable](a: MatrixView[T, _]) raises -> T:
    """Computes `det` by elimination."""
    _check_square(a, "det()")
    var n = a.nrows()
    var factors = _lu_core[T, with_l=False](a)
    ref U = factors[1]
    ref piv = factors[2]

    # Factors of size at least 1 and factors below 1 are taken in turn, so that
    # a partial product cannot overflow or underflow unless the determinant
    # does.
    var one = _one[T]()
    var result = _one[T]()
    var large = _next_factor(U, 0, small=False)
    var small = _next_factor(U, 0, small=True)
    while large < n or small < n:
        if small < n and (large == n or not _larger(one, result)):
            result = _mul(result, U._data[small * n + small])
            small = _next_factor(U, small + 1, small=True)
        else:
            result = _mul(result, U._data[large * n + large])
            large = _next_factor(U, large + 1, small=False)

    # Each swap that sorts the permutation changes the sign.
    for i in range(n):
        while piv[i] != i:
            piv.swap_elements(i, piv[i])
            result = _neg(result)
    return result^


def det[T: Copyable & Deinitable, //](a: MatrixView[T, _]) raises -> T:
    """Computes the determinant of a square matrix by elimination.

    Parameters:
        T: The type of the matrix elements: floating-point, decimal or complex.

    Args:
        a: The square matrix or view to reduce.

    Returns:
        The determinant, which is 1 for an empty matrix.

    Raises:
        ValueError: If the matrix is not square.
    """
    comptime if conforms_to(T, Numeric) and conforms_to(T, Equatable):
        comptime if T == BigInt:
            _check_square(a, "det()")
            return _det_bareiss(a)
    return _det_core[T](a)


def _check_rhs_rows(a: MatrixView, b_rows: Int, function: String) raises:
    """Raises unless b has as many rows as a."""
    if b_rows != a.nrows():
        raise ValueError(
            function=function,
            message=String(
                "Dimensions of A and b do not match: A is ",
                a.nrows(),
                "x",
                a.ncols(),
                " but b has ",
                b_rows,
                " rows.",
            ),
        )


def _solve_core[
    T: Copyable & Deinitable
](a: MatrixView[T, _], b: MatrixView[T, _], function: String) raises -> Matrix[
    T
]:
    """Computes `solve` with the given arithmetic."""
    _check_square(a, function)
    _check_rhs_rows(a, b.nrows(), function)
    var factors = _lu_core[T](a)
    return _solve_lu_core[T](factors[0], factors[1], factors[2], b, function)


def solve[
    T: Copyable & Deinitable, //
](A: MatrixView[T, _], b: MatrixView[T, _]) raises -> Matrix[T]:
    """Solves the linear system Ax = b for x, using LU decomposition.

    A is singular when elimination leaves an exact zero on U's diagonal, as
    in NumPy. A matrix that is only nearly singular is solved, and the
    answer is as large and as inaccurate as its condition number makes it.

    Parameters:
        T: The type of the matrix elements: floating-point, decimal or complex.

    Args:
        A: The square coefficient matrix or view.
        b: The right-hand side, an `n x 1` column or an `n x k` matrix for
            several right-hand sides.

    Returns:
        A new matrix holding the solution, with the shape of b.

    Raises:
        ValueError: If A is not square, if the shapes do not match, or if A is
            singular.
    """
    return _solve_core[T](A, b, "solve()")


# ===---------------------------------------------------------------------- ===#
# Solving from an LU factorisation
# ===---------------------------------------------------------------------- ===#
# `solve` is `lu` followed by two triangular solves. `solve_lu` is the second
# half alone, for a caller who factors A once and solves for many right-hand
# sides.
#
# L and U are read by index rather than through `_data`, so factors that a
# caller built or reordered work too, whatever their layout.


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


def _substitute_vector[
    T: Copyable & Deinitable, //, *, lower: Bool
](t: MatrixView[T, _], mut x: List[T], n: Int) raises -> Bool:
    """Solves a triangular system with one right-hand side by dot products.

    Subtracting rows one element long would not use the vector instructions.

    Returns:
        Whether it did. It needs scalars and rows that are contiguous.
    """
    comptime if conforms_to(T, Numeric):
        return False
    else:
        comptime S = Scalar[dtype_of[T]()]
        if not t.is_row_contiguous():
            return False
        ref entries = rebind[List[S]](x)
        ref triangle = rebind[MatrixView[S, t.origin]](t)
        for step in range(n):
            var i = step if lower else n - 1 - step
            var row = triangle._data.unsafe_ptr().unsafe_offset(
                t.offset() + i * t.row_stride()
            )
            comptime if lower:
                var known = dot(row, at(entries, 0), i)
                entries[i] -= known
            else:
                var known = dot(
                    row.unsafe_offset(i + 1), at(entries, i + 1), n - i - 1
                )
                entries[i] = (entries[i] - known) / row.unsafe_load(i)
        return True


def _back_substitute[
    T: Copyable & Deinitable
](U: MatrixView[T, _], mut x: List[T], n: Int, k: Int) raises:
    """Solves `U x = y` for an upper-triangular U, over y in place.

    `x` holds y, `n x k` in row-major order. Every step takes a multiple of one
    row from another, for all right-hand sides at once.
    """
    if k == 1 and _substitute_vector[lower=False](U, x, n):
        return
    for i in range(n - 1, -1, -1):
        for j in range(i + 1, n):
            _subtract_scaled(x, i * k, U[i, j], j * k, k)
        for j in range(k):
            x[i * k + j] = _div(x[i * k + j], U[i, i])


def _solve_lu_core[
    T: Copyable & Deinitable
](
    L: MatrixView[T, _],
    U: MatrixView[T, _],
    piv: List[Int],
    b: MatrixView[T, _],
    function: String,
) raises -> Matrix[T]:
    """Solves `P A x = L U x = P b` given the factors of `lu`.

    Parameters:
        T: The type of the elements.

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
    var k = b.ncols()
    for i in range(n):
        if _is_zero(U[i, i]):
            raise ValueError(
                function=function, message="The matrix is singular."
            )

    # x starts as the permuted right-hand side.
    var x = List[T](capacity=n * k)
    for i in range(n):
        for j in range(k):
            x.append(b[piv[i], j].copy())
    if k != 1 or not _substitute_vector[lower=True](L, x, n):
        for i in range(n):
            for j in range(i):
                _subtract_scaled(x, i * k, L[i, j], j * k, k)
    _back_substitute[T](U, x, n, k)
    return Matrix[T](x^, n, k)


def solve_lu[
    T: Copyable & Deinitable, //
](
    factors: Tuple[Matrix[T], Matrix[T], List[Int]],
    b: MatrixView[T, _],
) raises -> Matrix[T]:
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
        T: The type of the matrix elements.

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
    return _solve_lu_core[T](
        factors[0], factors[1], factors[2], b, "solve_lu()"
    )


def inv[T: Copyable & Deinitable, //](a: MatrixView[T, _]) raises -> Matrix[T]:
    """Computes the inverse of a square matrix, using LU decomposition.

    Parameters:
        T: The type of the matrix elements: floating-point, decimal or complex.

    Args:
        a: The square matrix or view to invert.

    Returns:
        A new matrix holding the inverse.

    Raises:
        ValueError: If the matrix is not square or is singular.
    """
    return _solve_core[T](a, _identity[T](a.nrows()), "inv()")


# ===---------------------------------------------------------------------- ===#
# Matrix power
# ===---------------------------------------------------------------------- ===#
# Repeated multiplication by squaring: `A ** 13` costs six products rather
# than twelve. The exponent is an `Int` because only a whole number of
# multiplications is defined; a fractional matrix power needs an
# eigendecomposition and is a different routine.


def _matrix_power_core[
    T: Copyable & Deinitable
](a: MatrixView[T, _], exponent: Int) raises -> Matrix[T]:
    """Computes `matrix_power` with the given arithmetic."""
    _check_square(a, "matrix_power()")
    var result = _identity[T](a.nrows())
    var base = a.to_matrix()
    if exponent < 0:
        comptime if _divides[T]():
            base = _solve_core[T](a, result, "matrix_power()")
        else:
            raise ValueError(
                function="matrix_power()",
                message=(
                    "An integer matrix has no integer inverse in general."
                    " Convert it first, e.g. `a.astype[Float64]()`, or to a"
                    " `Decimal` matrix for `BInt`."
                ),
            )
    var remaining = abs(exponent)
    while remaining > 0:
        if remaining % 2 == 1:
            result = _matmul(result, base)
        remaining //= 2
        if remaining > 0:
            base = _matmul(base, base)
    return result^


def matrix_power[
    T: Copyable & Deinitable, //
](a: MatrixView[T, _], exponent: Int) raises -> Matrix[T]:
    """Raises a square matrix to an integer power.

    `matrix_power(A, 3)` is `A @ A @ A`, `matrix_power(A, 0)` is the identity,
    and a negative exponent inverts first: `matrix_power(A, -2)` is
    `inv(A) @ inv(A)`. This is what `A ** n` calls.

    Parameters:
        T: The type of the matrix elements.

    Args:
        a: The square matrix or view to raise.
        exponent: The power to raise it to. May be negative.

    Returns:
        A new matrix holding the product.

    Raises:
        ValueError: If the matrix is not square, or if a negative exponent is
            asked of a singular matrix or of an integer one.
    """
    return _matrix_power_core[T](a, exponent)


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


def _check_least_squares(a: MatrixView, b_rows: Int) raises:
    """Raises unless the system is overdetermined and b fits it."""
    if a.nrows() < a.ncols():
        raise ValueError(
            function="lstsq()",
            message=String(
                (
                    "Least squares needs at least as many rows as columns, but"
                    " A is "
                ),
                a.nrows(),
                "x",
                a.ncols(),
                ".",
            ),
        )
    _check_rhs_rows(a, b_rows, "lstsq()")


def lstsq[
    dtype: DType, //
](
    A: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
) raises -> Matrix[Scalar[dtype]]:
    """Solves the least squares problem min ||Ax - b||₂ via QR decomposition.

    Works for overdetermined systems (m >= n). For multiple right-hand
    sides, b should have shape (m x k).

    Args:
        A: The coefficients, an m x n matrix or view.
        b: The right-hand sides, one in each column.

    Returns:
        The n x k matrix of solutions.

    Raises:
        ValueError: If A has fewer rows than columns, if the shapes do not
            match, or if a column of A is, up to rounding, a combination of the
            others. `pinv(A) @ b` gives the shortest solution in that case.
    """
    comptime assert dtype.is_floating_point(), _DIVIDES
    _check_least_squares(A, b.nrows())
    var n = A.ncols()
    var r = A.to_matrix()
    var x = b.to_matrix()
    _reflect(r, x)
    _check_full_rank[size=_abs_scalar[dtype]](r, A.nrows())
    # The first n rows of Q^H b are the right-hand side of R x = Q^H b.
    var data = x._data.copy()
    data.shrink(n * b.ncols())
    _back_substitute[Scalar[dtype]](r, data, n, b.ncols())
    return Matrix(data^, n, b.ncols())


def lstsq[
    d: DType, //
](
    A: MatrixView[Complex[d], _],
    b: MatrixView[Complex[d], _],
) raises -> Matrix[
    Complex[d]
]:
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
    _check_least_squares(A, b.nrows())
    var n = A.ncols()
    var r = A.to_matrix()
    var x = b.to_matrix()
    _reflect(r, x)
    _check_full_rank[size=_abs_complex[d]](r, A.nrows())
    # The first n rows of Q^H b are the right-hand side of R x = Q^H b.
    var data = x._data.copy()
    data.shrink(n * b.ncols())
    _back_substitute[Complex[d]](r, data, n, b.ncols())
    return Matrix(data^, n, b.ncols())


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
# One core serves both kinds of element. A complex column is stored as its real
# parts and then its imaginary parts, so that its norm, and a rotation by a real
# angle, are those of a real column of twice the length. Before the rotation,
# column q is multiplied by the conjugate of the phase of gamma = w_p^H w_q,
# which makes that inner product real; so is V's column q, so V stays unitary.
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


def _complete[
    dtype: DType, //, parts: Int
](mut u: List[Scalar[dtype]], rows: Int, known: Int, total: Int):
    """Fills columns `known` to `total - 1` of `u` to extend an orthonormal set.

    `u` is stored as in `_svd_core`. For each missing column the unit vector
    whose row of `u` has the least norm is made orthogonal to the columns so
    far and normalised. With `c < rows` columns known, its remainder has a norm
    of at least `1 / sqrt(rows)`, so it cannot cancel away. The second pass
    removes the rounding errors of the first.
    """
    var h = parts * rows
    var row_norms = List[Scalar[dtype]](length=rows, fill=0)
    for j in range(total):
        var uj = at(u, j * h)
        if j >= known:
            var best = 0
            for i in range(1, rows):
                if row_norms[i] < row_norms[best]:
                    best = i
            for i in range(h):
                u[j * h + i] = 0
            u[j * h + best] = 1
            for _pass in range(2):
                for k in range(j):
                    var uk = at(u, k * h)
                    var re = dot(uk, uj, h)
                    comptime if parts == 2:
                        var im = _imaginary_dot(uk, uj, rows)
                        add_scaled(uj, im, at(u, k * h + rows), rows)
                        add_scaled(at(u, j * h + rows), -im, uk, rows)
                    add_scaled(uj, -re, uk, h)
            var length = sqrt(dot(uj, uj, h))
            for i in range(h):
                u[j * h + i] /= length
        for i in range(h):
            row_norms[i % rows] += u[j * h + i] * u[j * h + i]


def _imaginary_dot[
    dtype: DType, //
](
    x: Pointer[Scalar[dtype], MutAnyOrigin],
    y: Pointer[Scalar[dtype], MutAnyOrigin],
    n: Int,
) -> Scalar[dtype]:
    """Returns the imaginary part of `x^H y` for two split complex columns."""
    return dot(x, y.unsafe_offset(n), n) - dot(x.unsafe_offset(n), y, n)


def _svd_core[
    dtype: DType, //, parts: Int
](mut w: List[Scalar[dtype]], rows: Int, cols: Int, full: Bool) raises -> Tuple[
    List[Scalar[dtype]], List[Scalar[dtype]], List[Scalar[dtype]]
]:
    """Runs one-sided Jacobi on the column-major `rows x cols` matrix `w`.

    Requires `rows >= cols`, and overwrites `w`. With `parts=2` the matrix is
    complex, and a column holds its `rows` real parts and then its imaginary
    ones. Norms and rotations are the same for both.

    Returns:
        The triple `(U, S, V)`, with `A = U[:, :cols] diag(S) V^H`. `U` has
        `rows` columns if `full` and else `cols`, `V` is `cols x cols`, and both
        are stored like `w`. `S` holds `cols` descending singular values.

    Raises:
        ValueError: If the input is not finite, or if the sweeps do not
            converge.
    """
    # See "Scaling" in the section comment.
    var scale = _power_of_two_below(_max_abs_or_raise(w))
    if scale != 1:
        for i in range(len(w)):
            w[i] /= scale
    var negligible = _negligible[dtype]()

    var wh = parts * rows  # The length of a column of W, and of V.
    var vh = parts * cols
    var v = List[Scalar[dtype]](length=vh * cols, fill=0)
    for i in range(cols):
        v[i * vh + i] = 1

    var tol = _svd_tol[dtype](rows)
    var converged = False
    for _sweep in range(_SVD_MAX_SWEEPS):
        var rotated = False
        for p in range(cols - 1):
            for q in range(p + 1, cols):
                var wp = at(w, p * wh)
                var wq = at(w, q * wh)
                var vq = at(v, q * vh)
                var alpha = dot(wp, wp, wh)
                var beta = dot(wq, wq, wh)
                # A zero or negligible column takes no part: see `_negligible`.
                if alpha < negligible or beta < negligible:
                    continue
                var gamma = dot(wp, wq, wh)
                var size = abs(gamma)
                var im = Scalar[dtype](0)
                comptime if parts == 2:
                    im = _imaginary_dot(wp, wq, rows)
                    size = Complex[dtype](gamma, im).norm()
                # Demmel and Veselic 1992, Alg. 4.1: the pair is orthogonal
                # when |gamma| / sqrt(alpha * beta) <= tol. The two roots are
                # taken apart so that the product cannot underflow.
                if size <= tol * sqrt(alpha) * sqrt(beta):
                    continue
                rotated = True
                comptime if parts == 2:
                    # Turn the phase of column q, so that gamma is real.
                    var c = gamma / size
                    var s = -im / size
                    rotate(wq, wq.unsafe_offset(rows), rows, c, s)
                    rotate(vq, vq.unsafe_offset(cols), cols, c, s)
                    gamma = size
                var cs, sn = _jacobi_cs(alpha, beta, gamma)
                rotate(wp, wq, wh, cs, sn)
                rotate(at(v, p * vh), vq, vh, cs, sn)
        if not rotated:
            converged = True
            break
    if not converged:
        raise ValueError(
            function="svd()",
            message=String(
                "Jacobi iteration did not converge in ",
                _SVD_MAX_SWEEPS,
                " sweeps.",
            ),
        )

    # The singular values are the norms of the columns, which are now
    # orthogonal. Each rotation leaves V's columns off unit length by a rounding
    # error, and W's by the same factor. Divide both by it.
    var norms = List[Scalar[dtype]](length=cols, fill=0)
    for j in range(cols):
        var length = sqrt(dot(at(v, j * vh), at(v, j * vh), vh))
        for i in range(vh):
            v[j * vh + i] /= length
        for i in range(wh):
            w[j * wh + i] /= length
        # Squares near or below the underflow threshold are inexact, so the
        # column is divided by its largest entry first.
        var squares = dot(at(w, j * wh), at(w, j * wh), wh)
        var largest = Scalar[dtype](1)
        if squares < sqrt(negligible):
            largest = 0
            for i in range(wh):
                largest = max(largest, abs(w[j * wh + i]))
            squares = 0
            if largest > 0:
                for i in range(wh):
                    var x = w[j * wh + i] / largest
                    squares += x * x
        norms[j] = largest * sqrt(squares)

    var order = _descending_order(norms)
    var ucols = rows if full else cols
    var u = List[Scalar[dtype]](length=wh * ucols, fill=0)
    var s = List[Scalar[dtype]](length=cols, fill=0)
    var v_sorted = List[Scalar[dtype]](length=vh * cols, fill=0)
    var known = 0
    for k in range(cols):
        var j = order[k]
        s[k] = norms[j] * scale
        for i in range(vh):
            v_sorted[k * vh + i] = v[j * vh + i]
        # A zero or negligible column has no left singular vector of its own
        # (a negligible one was never orthogonalised). These sort last, so
        # the columns still unset are one tail.
        if norms[j] >= sqrt(negligible):
            for i in range(wh):
                u[k * wh + i] = w[j * wh + i] / norms[j]
            known = k + 1
    _complete[parts](u, rows, known, ucols)
    return (u^, s^, v_sorted^)


def _split_scalar[d: DType](x: Scalar[d]) -> Tuple[Scalar[d], Scalar[d]]:
    return (x, 0)


def _join_scalar[d: DType](re: Scalar[d], im: Scalar[d]) -> Scalar[d]:
    return re


def _split_complex[d: DType](x: Complex[d]) -> Tuple[Scalar[d], Scalar[d]]:
    return (x.re(), x.im())


def _join_complex[d: DType](re: Scalar[d], im: Scalar[d]) -> Complex[d]:
    return Complex[d](re, im)


def _svd[
    T: Copyable & Deinitable,
    dtype: DType,
    //,
    parts: Int,
    split: def(T) thin -> Tuple[Scalar[dtype], Scalar[dtype]],
    join: def(Scalar[dtype], Scalar[dtype]) thin -> T,
](a: MatrixView[T, _], full: Bool) raises -> Tuple[
    Matrix[T], List[Scalar[dtype]], Matrix[T]
]:
    """Computes `svd` of a matrix with at least as many rows as columns.

    `Float16` is worked out in `Float32`, since the squares of the columns do
    not fit in its range.
    """
    comptime wide = DType.float32 if dtype == DType.float16 else dtype
    var m = a.nrows()
    var n = a.ncols()
    var w = List[Scalar[wide]](length=parts * m * n, fill=0)
    for j in range(n):
        for i in range(m):
            var re, im = split(a[i, j])
            w[parts * j * m + i] = re.cast[wide]()
            comptime if parts == 2:
                w[parts * j * m + m + i] = im.cast[wide]()
    var usv = _svd_core[parts](w, m, n, full)

    def to_matrix(x: List[Scalar[wide]], rows: Int, cols: Int) {} -> Matrix[T]:
        var data = List[T](capacity=rows * cols)
        for i in range(rows):
            for j in range(cols):
                var k = parts * j * rows + i
                var im = Scalar[dtype](0)
                comptime if parts == 2:
                    im = x[k + rows].cast[dtype]()
                data.append(join(x[k].cast[dtype](), im))
        return Matrix[T](data^, rows, cols)

    return (
        to_matrix(usv[0], m, m if full else n),
        [s.cast[dtype]() for s in usv[1]],
        conj_transpose(to_matrix(usv[2], n, n)),
    )


def svd[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _], *, full_matrices: Bool = True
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
    compile time; convert first, e.g. `a.astype[Float64]()`.

    Parameters:
        dtype: The data type of the matrix elements. Must be floating-point.

    Args:
        a: The matrix or view to decompose.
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
        " `a.astype[Float64]()`."
    )
    comptime factor = _svd[
        parts=1, split=_split_scalar[dtype], join=_join_scalar[dtype]
    ]
    if a.nrows() >= a.ncols():
        return factor(a, full_matrices)
    # A^H = U S V^H gives A = V S U^H.
    var usv = factor(transpose(a), full_matrices)
    return (transpose(usv[2]), usv[1].copy(), transpose(usv[0]))


def svd[
    d: DType, //
](a: MatrixView[Complex[d], _], *, full_matrices: Bool = True) raises -> Tuple[
    Matrix[Complex[d]], List[Scalar[d]], Matrix[Complex[d]]
]:
    """Computes the singular value decomposition of a complex matrix.

    As the real overload, with `Vh` the conjugate transpose of `V`: `U` and
    `Vh` are unitary (`conj_transpose(U) @ U` is the identity, and so for
    `Vh`) and `A = U diag(S) Vh`. The singular values are real, as is `S`.

    Parameters:
        d: The component dtype of the matrix elements.

    Args:
        a: The matrix or view to decompose.
        full_matrices: Whether `U` and `Vh` are square.

    Returns:
        The triple `(U, S, Vh)`.

    Raises:
        ValueError: If the matrix holds a NaN or an infinity, or if the
            iteration does not converge.
    """
    comptime factor = _svd[
        parts=2, split=_split_complex[d], join=_join_complex[d]
    ]
    if a.nrows() >= a.ncols():
        return factor(a, full_matrices)
    var usv = factor(conj_transpose(a), full_matrices)
    return (conj_transpose(usv[2]), usv[1].copy(), conj_transpose(usv[0]))


# ===---------------------------------------------------------------------- ===#
# Symmetry
# ===---------------------------------------------------------------------- ===#
# As SciPy's `scipy.linalg.issymmetric`: a non-square matrix raises, an empty
# one is symmetric, the comparison is exact unless a tolerance is given, and a
# complex matrix is compared with its plain transpose, not the conjugate one.
# Only the pairs above the diagonal are compared; an entry on the diagonal
# faces itself.


def issymmetric[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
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

    Args:
        a: The square matrix or view to test.
        atol: The absolute tolerance. Defaults to 0.
        rtol: The relative tolerance. Defaults to 0.

    Returns:
        True if the matrix is symmetric within the tolerances.

    Raises:
        ValueError: If the matrix is not square.
    """
    _check_square(a, "issymmetric()")
    var exact = atol == 0 and rtol == 0
    for i in range(a.nrows()):
        for j in range(i + 1, a.ncols()):
            var x = a[i, j]
            var y = a[j, i]
            if x == y:
                continue
            if exact:
                return False
            var fa = Float64(x)
            var fb = Float64(y)
            # Written as `not (<=)` so that a NaN, for which `<=` is false,
            # fails the test rather than passing it.
            if not (abs(fa - fb) <= atol + rtol * abs(fb)):
                return False
    return True


def issymmetric[
    d: DType, //
](
    a: MatrixView[Complex[d], _],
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

    Args:
        a: The square matrix or view to test.
        atol: The absolute tolerance. Defaults to 0.
        rtol: The relative tolerance. Defaults to 0.

    Returns:
        True if the matrix is symmetric within the tolerances.

    Raises:
        ValueError: If the matrix is not square.
    """
    _check_square(a, "issymmetric()")
    var exact = atol == 0 and rtol == 0
    for i in range(a.nrows()):
        for j in range(i + 1, a.ncols()):
            ref x = a[i, j]
            ref y = a[j, i]
            if x == y:
                continue
            if exact:
                return False
            var gap = Float64((x - y).norm())
            if not (gap <= atol + rtol * Float64(y.norm())):
                return False
    return True


def issymmetric[
    T: Numeric & Comparable, //
](a: MatrixView[T, _]) raises -> Bool:
    """Returns whether a square matrix of exact numbers equals its transpose.

    `BInt`, `Decimal` and `Dec128` carry no rounding error, so the test is
    always exact and takes no tolerance.

    Parameters:
        T: The type of the matrix elements.

    Args:
        a: The square matrix or view to test.

    Returns:
        True if every `a[i, j]` equals `a[j, i]`.

    Raises:
        ValueError: If the matrix is not square.
    """
    _check_square(a, "issymmetric()")
    for i in range(a.nrows()):
        for j in range(i + 1, a.ncols()):
            if a[i, j] != a[j, i]:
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
# The arbitrary-precision types get their own core, `_norm_numeric`, whose result
# is an element and not a `Scalar`.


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
    //,
    size: def(T) thin -> Scalar[dtype],
    squared_size: def(T) thin -> Scalar[accumulator_dtype[dtype]()],
](a: MatrixView[T, _], ord: String) raises -> Scalar[dtype]:
    """Computes the norm named by `ord` when the result is a `Scalar`.

    Parameters:
        T: The element type: `Scalar[dtype]` or `Complex[dtype]`.
        dtype: The dtype of the result.
        size: Returns the absolute value or magnitude of an element.
        squared_size: Returns the square of `size`, widened before squaring.

    Args:
        a: The matrix or view to measure.
        ord: The order, already checked by `_check_norm_ord`.

    Returns:
        The norm.

    Raises:
        ValueError: If `ord` is "-1" or "-inf" and there are no columns or
            rows to take the smallest sum of.
    """
    if ord == "fro":
        var acc = Scalar[accumulator_dtype[dtype]()](0)
        comptime if T == Scalar[dtype]:
            acc = sum_squares(
                rebind[MatrixView[Scalar[dtype], a.origin]](a), acc
            )
        else:
            for i in range(a.nrows()):
                for j in range(a.ncols()):
                    acc += squared_size(a[i, j])
        return sqrt(acc).cast[dtype]()

    var over_columns, take_max, lanes, lane_len = _norm_lanes(
        ord, a.nrows(), a.ncols()
    )
    var best: Scalar[dtype] = 0
    for lane in range(lanes):
        var acc = Scalar[accumulator_dtype[dtype]()](0)
        for k in range(lane_len):
            var i = k if over_columns else lane
            var j = lane if over_columns else k
            acc += size(a.unsafe_get(i, j)).cast[accumulator_dtype[dtype]()]()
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
    T: Numeric & Comparable & Rootable, //
](a: MatrixView[T, _], ord: String) raises -> T:
    """Computes the norm named by `ord` over arbitrary-precision elements.

    Parameters:
        T: The element type.

    Args:
        a: The matrix or view to measure.
        ord: The order, already checked by `_check_norm_ord`.

    Returns:
        The norm.

    Raises:
        ValueError: If `ord` is "-1" or "-inf" and there are no columns or
            rows to take the smallest sum of.
    """
    if ord == "fro":
        var acc = T.zero()
        for i in range(a.nrows()):
            for j in range(a.ncols()):
                acc = acc + a[i, j] * a[i, j]
        return acc.sqrt()

    var over_columns, take_max, lanes, lane_len = _norm_lanes(
        ord, a.nrows(), a.ncols()
    )
    var best = T.zero()
    for lane in range(lanes):
        var s = T.zero()
        for k in range(lane_len):
            var i = k if over_columns else lane
            var j = lane if over_columns else k
            ref x = a[i, j]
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
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _], ord: String = "fro") raises -> Scalar[dtype]:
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

    Args:
        a: The matrix or view to measure.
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
                " `a.astype[Float64]()`.",
            )
    else:
        if ord in ("2", "-2", "nuc"):
            for i in range(a.nrows()):
                for j in range(a.ncols()):
                    if a[i, j] != a[i, j]:
                        return a[i, j]
            var usv = svd(a, full_matrices=False)
            return _norm_singular[dtype](usv[1], ord)
    return _norm_scalar[
        size=_abs_scalar[dtype], squared_size=_square_scalar[dtype]
    ](a, ord)


def norm[
    T: Numeric & Comparable & Rootable, //
](a: MatrixView[T, _], ord: String = "fro") raises -> T:
    """Computes a matrix norm over arbitrary-precision elements.

    `ord` is as in the floating-point overload. The "1", "-1", "inf" and
    "-inf" norms are sums and comparisons, so over `BInt`, `Decimal` and
    `Dec128` they are exact.

    Parameters:
        T: The type of the matrix elements.

    Args:
        a: The matrix or view to measure.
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
    return _norm_numeric(a, ord)


def norm[
    d: DType, //
](a: MatrixView[Complex[d], _], ord: String = "fro") raises -> Scalar[d]:
    """Computes a matrix norm over complex elements.

    `ord` is as in the floating-point overload, with the magnitude of each
    element in place of its absolute value. The norm is a real number.

    Parameters:
        d: The component dtype of the matrix elements.

    Args:
        a: The matrix or view to measure.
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
        for i in range(a.nrows()):
            for j in range(a.ncols()):
                var size = _abs_complex[d](a[i, j])
                if size != size:
                    return size
        var usv = svd(a, full_matrices=False)
        return _norm_singular[d](usv[1], ord)
    return _norm_scalar[size=_abs_complex[d], squared_size=_square_complex[d]](
        a, ord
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
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _]) raises -> Scalar[dtype]:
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

    Args:
        a: The matrix or view to measure.

    Returns:
        The condition number, of the same type as the elements.

    Raises:
        ValueError: If the matrix is empty or holds an infinity, or if `svd`
            does not converge.
    """
    comptime assert dtype.is_floating_point(), (
        "cond needs a floating-point element type: it calls svd. Convert"
        " first, e.g. `a.astype[Float64]()`."
    )
    for i in range(a.nrows()):
        for j in range(a.ncols()):
            if a[i, j] != a[i, j]:
                return a[i, j]
    var usv = svd(a, full_matrices=False)
    return _cond_from_singular[dtype](usv[1])


def cond[d: DType, //](a: MatrixView[Complex[d], _]) raises -> Scalar[d]:
    """Computes the condition number of a complex matrix in the 2-norm.

    It is defined as in the floating-point overload and is a real number.

    Parameters:
        d: The component dtype of the matrix elements.

    Args:
        a: The matrix or view to measure.

    Returns:
        The condition number, a real number of the component dtype.

    Raises:
        ValueError: If the matrix is empty or holds an infinity, or if `svd`
            does not converge.
    """
    for i in range(a.nrows()):
        for j in range(a.ncols()):
            var size = _abs_complex[d](a[i, j])
            if size != size:
                return size
    var usv = svd(a, full_matrices=False)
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
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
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

    Args:
        a: The matrix or view to measure.
        tol: The threshold below which a singular value counts as zero.

    Returns:
        The rank, between 0 and `min(m, n)`.

    Raises:
        ValueError: If the matrix holds a NaN or an infinity, or if `svd`
            does not converge.
    """
    comptime assert dtype.is_floating_point(), (
        "matrix_rank needs a floating-point element type: it calls svd."
        " Convert first, e.g. `a.astype[Float64]()`."
    )
    var usv = svd(a, full_matrices=False)
    return _rank_from_singular[dtype](usv[1], tol, max(a.nrows(), a.ncols()))


def matrix_rank[
    d: DType, //
](
    a: MatrixView[Complex[d], _],
    *,
    tol: Optional[Scalar[d]] = None,
) raises -> Int:
    """Computes the rank of a complex matrix from its singular values.

    It is defined as in the floating-point overload; `tol` is a real number.

    Parameters:
        d: The component dtype of the matrix elements.

    Args:
        a: The matrix or view to measure.
        tol: The threshold below which a singular value counts as zero.

    Returns:
        The rank, between 0 and `min(m, n)`.

    Raises:
        ValueError: If the matrix holds a NaN or an infinity, or if `svd`
            does not converge.
    """
    var usv = svd(a, full_matrices=False)
    return _rank_from_singular[d](usv[1], tol, max(a.nrows(), a.ncols()))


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
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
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

    Args:
        a: The `m x n` matrix or view to invert.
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
        " first, e.g. `a.astype[Float64]()`."
    )
    var m = a.nrows()
    var n = a.ncols()
    var usv = svd(a, full_matrices=False)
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
    return Matrix[Scalar[dtype]](data^, n, m)


def pinv[
    d: DType, //
](
    a: MatrixView[Complex[d], _],
    *,
    rcond: Optional[Scalar[d]] = None,
) raises -> Matrix[Complex[d]]:
    """Computes the Moore-Penrose pseudo-inverse of a complex matrix.

    It is defined as in the floating-point overload, with the conjugate
    transposes of `U` and `Vh`: `V diag(1 / S) U^H`. `rcond` is a real number.

    Parameters:
        d: The component dtype of the matrix elements.

    Args:
        a: The `m x n` matrix or view to invert.
        rcond: The cutoff for small singular values, relative to the
            largest.

    Returns:
        The `n x m` pseudo-inverse, a new row-major matrix.

    Raises:
        ValueError: If the matrix holds a NaN or an infinity, or if `svd`
            does not converge.
    """
    var m = a.nrows()
    var n = a.ncols()
    var usv = svd(a, full_matrices=False)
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
    return Matrix[Complex[d]](data^, n, m)
