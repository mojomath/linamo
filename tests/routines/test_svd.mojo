"""
Tests for `svd`: reconstruction, orthogonality, ordering, shapes, edge cases,
views and layouts, and the complex and `Float32` overloads.

Integer and `BInt` matrices are refused at compile time, so there is no
runtime test for them.
"""

import std.testing as testing
from std.math import nan, sqrt

import linamo as la
from linamo.routines.linalg import svd
from linamo.types.complex import CFloat64


# ===----------------------------------------------------------------------===#
# Helpers
# ===----------------------------------------------------------------------===#
# Each helper checks the whole contract of one call, so a test only has to say
# which matrix and which mode. The tolerance is relative to the largest
# singular value, since that sets the size of the rounding errors.


def _check_real(a: la.Matrix[Float64], full: Bool, tol: Float64 = 1e-12) raises:
    """Asserts the shapes, ordering, reconstruction and orthogonality."""
    var m = a.nrows()
    var n = a.ncols()
    var k = min(m, n)
    var r = svd(a, full_matrices=full)
    ref U = r[0]
    ref S = r[1]
    ref Vh = r[2]

    testing.assert_equal(len(S), k)
    testing.assert_equal(U.nrows(), m)
    testing.assert_equal(U.ncols(), m if full else k)
    testing.assert_equal(Vh.nrows(), n if full else k)
    testing.assert_equal(Vh.ncols(), n)

    var scale = 1.0
    if k > 0:
        scale += S[0]
    for i in range(k):
        testing.assert_true(S[i] >= 0, "S must be non-negative")
        if i > 0:
            testing.assert_true(S[i - 1] >= S[i], "S must be descending")

    # A == U[:, :k] diag(S) Vh[:k, :]
    for i in range(m):
        for j in range(n):
            var s = 0.0
            for p in range(k):
                s += U[i, p] * S[p] * Vh[p, j]
            testing.assert_almost_equal(
                s,
                a[i, j],
                String("reconstruction at ", i, ",", j),
                atol=tol * scale,
            )

    # U^T U == I and Vh Vh^T == I.
    for p in range(U.ncols()):
        for q in range(U.ncols()):
            var s = 0.0
            for i in range(m):
                s += U[i, p] * U[i, q]
            var want = 1.0 if p == q else 0.0
            testing.assert_almost_equal(
                s, want, String("U^T U at ", p, ",", q), atol=tol
            )
    for p in range(Vh.nrows()):
        for q in range(Vh.nrows()):
            var s = 0.0
            for j in range(n):
                s += Vh[p, j] * Vh[q, j]
            var want = 1.0 if p == q else 0.0
            testing.assert_almost_equal(
                s, want, String("Vh Vh^T at ", p, ",", q), atol=tol
            )


def _check_complex(
    a: la.Matrix[CFloat64], full: Bool, tol: Float64 = 1e-12
) raises:
    """The complex twin of `_check_real`: unitarity and a real `S`."""
    var m = a.nrows()
    var n = a.ncols()
    var k = min(m, n)
    var r = svd(a, full_matrices=full)
    ref U = r[0]
    ref S = r[1]
    ref Vh = r[2]

    testing.assert_equal(len(S), k)
    testing.assert_equal(U.nrows(), m)
    testing.assert_equal(U.ncols(), m if full else k)
    testing.assert_equal(Vh.nrows(), n if full else k)
    testing.assert_equal(Vh.ncols(), n)

    var scale = 1.0
    if k > 0:
        scale += S[0]
    for i in range(k):
        testing.assert_true(S[i] >= 0, "S must be non-negative")
        if i > 0:
            testing.assert_true(S[i - 1] >= S[i], "S must be descending")

    for i in range(m):
        for j in range(n):
            var re = 0.0
            var im = 0.0
            for p in range(k):
                var t = U[i, p] * Vh[p, j]
                re += S[p] * t.re()
                im += S[p] * t.im()
            testing.assert_almost_equal(
                re, a[i, j].re(), "reconstruction re", atol=tol * scale
            )
            testing.assert_almost_equal(
                im, a[i, j].im(), "reconstruction im", atol=tol * scale
            )

    # U^H U == I: entry (p, q) is sum_i conj(U[i, p]) U[i, q].
    for p in range(U.ncols()):
        for q in range(U.ncols()):
            var re = 0.0
            var im = 0.0
            for i in range(m):
                var t = U[i, p].conj() * U[i, q]
                re += t.re()
                im += t.im()
            testing.assert_almost_equal(
                re, 1.0 if p == q else 0.0, "U^H U re", atol=tol
            )
            testing.assert_almost_equal(im, 0.0, "U^H U im", atol=tol)
    # Vh Vh^H == I: entry (p, q) is sum_j Vh[p, j] conj(Vh[q, j]).
    for p in range(Vh.nrows()):
        for q in range(Vh.nrows()):
            var re = 0.0
            var im = 0.0
            for j in range(n):
                var t = Vh[p, j] * Vh[q, j].conj()
                re += t.re()
                im += t.im()
            testing.assert_almost_equal(
                re, 1.0 if p == q else 0.0, "Vh Vh^H re", atol=tol
            )
            testing.assert_almost_equal(im, 0.0, "Vh Vh^H im", atol=tol)


# ===----------------------------------------------------------------------===#
# Known values
# ===----------------------------------------------------------------------===#


def test_svd_2x2_known_values() raises:
    """Test the singular values of [[1, 2], [3, 4]], 5.4649857 and 0.3659662."""
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    var r = svd(a)
    ref S = r[1]
    testing.assert_almost_equal(S[0], 5.464985704219043, atol=1e-13)
    testing.assert_almost_equal(S[1], 0.36596619062625746, atol=1e-13)
    _check_real(a, True)


def test_svd_diagonal_is_sorted_and_made_positive() raises:
    """Test that a diagonal matrix gives its entries by magnitude, descending.
    """
    var a = la.matrix[Float64](
        [[1.0, 0.0, 0.0], [0.0, -5.0, 0.0], [0.0, 0.0, 3.0]]
    )
    var r = svd(a)
    ref S = r[1]
    testing.assert_equal(S[0], 5.0)
    testing.assert_equal(S[1], 3.0)
    testing.assert_equal(S[2], 1.0)
    _check_real(a, True)


def test_svd_identity() raises:
    """Test that the identity has every singular value equal to one."""
    var a = la.eye[Float64](4)
    var r = svd(a)
    ref S = r[1]
    for i in range(4):
        testing.assert_equal(S[i], 1.0)
    _check_real(a, True)


# ===----------------------------------------------------------------------===#
# Shapes
# ===----------------------------------------------------------------------===#


def test_svd_square() raises:
    """Test a square matrix in both modes."""
    var a = la.matrix[Float64](
        [[4.0, -1.0, 2.0], [0.5, 3.0, -2.0], [1.0, 1.0, 7.0]]
    )
    _check_real(a, True)
    _check_real(a, False)


def test_svd_tall() raises:
    """Test a tall matrix, which is factored as it stands."""
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 9.0]])
    _check_real(a, True)
    _check_real(a, False)


def test_svd_wide() raises:
    """Test a wide matrix, which is factored through its transpose."""
    var a = la.matrix[Float64](
        [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 9.0], [0.0, -1.0, 2.0, 1.0]]
    )
    _check_real(a, True)
    _check_real(a, False)


def test_svd_full_matrices_shapes() raises:
    """Test the shapes of `U` and `Vh` in both modes, tall and wide."""
    var tall = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    var full = svd(tall)
    testing.assert_equal(full[0].nrows(), 3)
    testing.assert_equal(full[0].ncols(), 3)
    testing.assert_equal(full[2].nrows(), 2)
    var thin = svd(tall, full_matrices=False)
    testing.assert_equal(thin[0].nrows(), 3)
    testing.assert_equal(thin[0].ncols(), 2)
    testing.assert_equal(thin[2].nrows(), 2)
    testing.assert_equal(thin[2].ncols(), 2)

    var wide = la.matrix[Float64]([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    var wfull = svd(wide)
    testing.assert_equal(wfull[0].ncols(), 2)
    testing.assert_equal(wfull[2].nrows(), 3)
    var wthin = svd(wide, full_matrices=False)
    testing.assert_equal(wthin[0].ncols(), 2)
    testing.assert_equal(wthin[2].nrows(), 2)
    testing.assert_equal(wthin[2].ncols(), 3)


def test_svd_wide_and_its_transpose_share_singular_values() raises:
    """Test that A and its transpose have the same singular values."""
    var a = la.matrix[Float64]([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    var s1 = svd(a)[1].copy()
    var s2 = svd(la.transpose(a))[1].copy()
    for i in range(2):
        testing.assert_almost_equal(s1[i], s2[i], atol=1e-13)


def test_svd_random_matrices() raises:
    """Test seeded random matrices of several shapes, one of them large."""
    la.seed(11)
    var shapes: List[Tuple[Int, Int]] = [(5, 5), (12, 7), (7, 12), (40, 25)]
    for shape in shapes:
        var a = la.randn(shape[0], shape[1])
        _check_real(a, True, tol=1e-11)
        _check_real(a, False, tol=1e-11)


# ===----------------------------------------------------------------------===#
# Degenerate matrices
# ===----------------------------------------------------------------------===#


def test_svd_1x1() raises:
    """Test a 1 x 1 matrix, whose sign lands in `U` or `Vh`."""
    var a = la.matrix[Float64]([[-3.0]])
    var r = svd(a)
    ref S = r[1]
    testing.assert_equal(S[0], 3.0)
    testing.assert_almost_equal(r[0][0, 0] * r[2][0, 0], -1.0)
    _check_real(a, True)


def test_svd_zero_matrix() raises:
    """Test that a zero matrix has zero singular values and orthogonal factors.
    """
    var a = la.zeros[Float64](3, 2)
    var r = svd(a)
    ref S = r[1]
    testing.assert_equal(S[0], 0.0)
    testing.assert_equal(S[1], 0.0)
    _check_real(a, True)
    _check_real(a, False)
    _check_real(la.zeros[Float64](2, 3), True)


def test_svd_rank_deficient() raises:
    """Test that [[1..3], [4..6], [7..9]] has rank two, and a full basis."""
    var a = la.matrix[Float64](
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
    )
    var r = svd(a)
    ref S = r[1]
    testing.assert_almost_equal(S[0], 16.84810335261421, atol=1e-12)
    testing.assert_almost_equal(S[1], 1.0683695, atol=1e-7)
    testing.assert_true(S[2] < 1e-14, "the third singular value is zero")
    _check_real(a, True)
    _check_real(a, False)


def test_svd_rank_one_and_repeated_columns() raises:
    """Test rank one, tall and wide, where U needs completing."""
    var tall = la.matrix[Float64]([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    _check_real(tall, True)
    _check_real(tall, False)
    _check_real(la.transpose(tall), True)
    var r = svd(tall)
    ref S = r[1]
    testing.assert_almost_equal(S[0], sqrt(70.0), atol=1e-13)
    testing.assert_true(S[1] < 1e-14)


def test_svd_empty() raises:
    """Test that an empty matrix gives an empty `S` and square factors."""
    var a = la.zeros[Float64](0, 3)
    var r = svd(a)
    testing.assert_equal(len(r[1]), 0)
    testing.assert_equal(r[0].nrows(), 0)
    testing.assert_equal(r[2].nrows(), 3)
    testing.assert_equal(r[2].ncols(), 3)


def test_svd_wide_range_of_scales() raises:
    """Test columns of very different magnitude, Jacobi's strength."""
    var a = la.matrix[Float64](
        [[1.0e8, 1.0, 1.0e-8], [1.0e8, 2.0, 3.0e-8], [1.0e8, 3.0, 2.0e-8]]
    )
    var r = svd(a)
    ref S = r[1]
    testing.assert_true(S[0] > S[1] and S[1] > S[2] and S[2] > 0)
    _check_real(a, True, tol=1e-9)


# ===----------------------------------------------------------------------===#
# Very large and very small entries
# ===----------------------------------------------------------------------===#
# The squared column norms of these matrices overflow or underflow, though the
# singular values themselves are representable. `svd` scales the input by a
# power of two first, so the values come out to full precision. The expected
# values are those of [[1, 2], [3, 4]], scaled.


def test_svd_very_large_entries() raises:
    """Test entries whose squares overflow."""
    var a = la.matrix[Float64]([[1e200, 2e200], [3e200, 4e200]])
    var r = svd(a)
    ref U = r[0]
    ref S = r[1]
    ref Vh = r[2]
    testing.assert_almost_equal(S[0] / 1e200, 5.464985704219043, atol=1e-13)
    testing.assert_almost_equal(S[1] / 1e200, 0.3659661906262578, atol=1e-13)
    for i in range(2):
        for j in range(2):
            var s = 0.0
            for p in range(2):
                s += U[i, p] * (S[p] / 1e200) * Vh[p, j]
            testing.assert_almost_equal(s, a[i, j] / 1e200, atol=1e-13)


def test_svd_very_small_entries() raises:
    """Test entries whose squares underflow to zero."""
    var a = la.matrix[Float64]([[1e-200, 2e-200], [3e-200, 4e-200]])
    var S = svd(a)[1].copy()
    testing.assert_almost_equal(S[0] / 1e-200, 5.464985704219043, atol=1e-13)
    testing.assert_almost_equal(S[1] / 1e-200, 0.3659661906262578, atol=1e-13)


def test_svd_float32_large_and_small_entries() raises:
    """Test the same in `Float32`, whose range ends near 1e38."""
    var big = la.matrix[Float32]([[1e30, 2e30], [3e30, 4e30]])
    var S = svd(big)[1].copy()
    testing.assert_almost_equal(S[0] / 1e30, 5.4649857, atol=1e-5)
    testing.assert_almost_equal(S[1] / 1e30, 0.3659662, atol=1e-5)
    var small = la.matrix[Float32]([[1e-30, 2e-30], [3e-30, 4e-30]])
    var T = svd(small)[1].copy()
    testing.assert_almost_equal(T[0] / 1e-30, 5.4649857, atol=1e-5)
    testing.assert_almost_equal(T[1] / 1e-30, 0.3659662, atol=1e-5)


def test_svd_complex_very_large_entries() raises:
    """Test a complex matrix whose squared entries overflow."""
    var a = la.from_string[CFloat64]("[[3e200i, 0], [0, -4e200]]")
    var S = svd(a)[1].copy()
    testing.assert_almost_equal(S[0] / 1e200, 4.0, atol=1e-13)
    testing.assert_almost_equal(S[1] / 1e200, 3.0, atol=1e-13)


def test_svd_negligible_column() raises:
    """Test a column far below the others, whose squared norm underflows.

    Its singular value is below anything `Float64` can tell from zero next to
    the other one, so only the large value, the ordering and the
    orthogonality of the factors are checked. It used to stop the iteration
    from converging.
    """
    var a = la.matrix[Float64]([[1e-170, 1.0], [0.0, 1.0]])
    var r = svd(a)
    ref S = r[1]
    testing.assert_almost_equal(S[0], sqrt(2.0), atol=1e-14)
    testing.assert_true(S[1] >= 0 and S[1] < 1e-150)
    _check_real(a, True)
    _check_real(a, False)


def test_svd_tiny_singular_value_is_not_zero() raises:
    """Test singular values whose squares underflow next to the largest.

    The column norm is taken from scaled entries, so the value comes back
    with full relative accuracy where it used to come back as 0.
    """
    var a = la.matrix[Float64]([[1.0, 0.0], [0.0, 1e-200]])
    ref S = svd(a)[1]
    testing.assert_almost_equal(S[0], 1.0)
    testing.assert_almost_equal(S[1], 1e-200, rtol=1e-14, atol=0.0)
    var b = la.matrix[Float64]([[1.0, 1.0], [0.0, 1e-200]])
    testing.assert_almost_equal(
        svd(b)[1][1], 1e-200 / sqrt(2.0), rtol=1e-12, atol=0.0
    )
    var c = la.matrix[Float64]([[1.0, 0.0], [0.0, 1e-160]])
    testing.assert_almost_equal(svd(c)[1][1], 1e-160, rtol=1e-14, atol=0.0)
    var z = la.from_string[CFloat64]("[[1, 0], [0, 0+1e-200i]]")
    testing.assert_almost_equal(svd(z)[1][1], 1e-200, rtol=1e-14, atol=0.0)
    var f = la.matrix[Float32]([[1.0, 0.0], [0.0, 1e-30]])
    testing.assert_almost_equal(
        svd(f)[1][1], Float32(1e-30), rtol=1e-5, atol=0.0
    )


# ===----------------------------------------------------------------------===#
# Layouts and views
# ===----------------------------------------------------------------------===#


def test_svd_f_order() raises:
    """Test that a column-major input gives the singular values of row-major."""
    var c = la.matrix[Float64](
        [[1.0, -1.0, 4.0], [2.0, 4.0, -2.0], [1.0, 4.0, 2.0], [0.0, 1.0, 3.0]]
    )
    var f = la.contiguous(c, order="F")
    var sc = svd(c)[1].copy()
    var sf = svd(f)[1].copy()
    for i in range(3):
        testing.assert_almost_equal(sc[i], sf[i], atol=1e-13)
    _check_real(f, True)
    _check_real(la.transpose(f), True)


def test_svd_of_a_view() raises:
    """Test a view into a larger matrix, which `svd` takes without a copy."""
    var big = la.matrix[Float64](
        [
            [9.0, 9.0, 9.0, 9.0],
            [9.0, 1.0, 2.0, 9.0],
            [9.0, 3.0, 4.0, 9.0],
            [9.0, 5.0, 6.0, 9.0],
        ]
    )
    var v = big[1:4, 1:3]
    var r = svd(v)
    var owned = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    var want = svd(owned)[1].copy()
    ref S = r[1]
    for i in range(2):
        testing.assert_almost_equal(S[i], want[i], atol=1e-13)


def test_svd_of_a_strided_view() raises:
    """Test a view that steps over rows and columns."""
    var big = la.matrix[Float64](
        [
            [1.0, 9.0, 2.0, 9.0],
            [9.0, 9.0, 9.0, 9.0],
            [3.0, 9.0, 4.0, 9.0],
        ]
    )
    var v = big[0:3:2, 0:4:2]  # [[1, 2], [3, 4]]
    var r = svd(v)
    ref S = r[1]
    testing.assert_almost_equal(S[0], 5.464985704219043, atol=1e-13)
    testing.assert_almost_equal(S[1], 0.36596619062625746, atol=1e-13)


# ===----------------------------------------------------------------------===#
# Errors
# ===----------------------------------------------------------------------===#


def test_svd_nan_raises() raises:
    """Test that a NaN or an infinity raises rather than looping."""
    var a = la.matrix[Float64]([[1.0, nan[DType.float64]()], [3.0, 4.0]])
    var raised = False
    try:
        _ = svd(a)
    except:
        raised = True
    testing.assert_true(raised, "Expected ValueError for a NaN")

    var inf = la.matrix[Float64]([[1.0, 2.0], [3.0, 1.0 / 0.0]])
    raised = False
    try:
        _ = svd(inf)
    except:
        raised = True
    testing.assert_true(raised, "Expected ValueError for an infinity")


# ===----------------------------------------------------------------------===#
# Float32
# ===----------------------------------------------------------------------===#


def test_svd_float32() raises:
    """Test the `Float32` overload against the `Float64` singular values."""
    var a = la.matrix[Float32]([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    var r = svd(a)
    ref U = r[0]
    ref S = r[1]
    ref Vh = r[2]
    testing.assert_almost_equal(S[0], 9.52551809, atol=1e-5)
    testing.assert_almost_equal(S[1], 0.51430058, atol=1e-5)
    for i in range(3):
        for j in range(2):
            var s = Float32(0)
            for p in range(2):
                s += U[i, p] * S[p] * Vh[p, j]
            testing.assert_almost_equal(s, a[i, j], atol=1e-5)
    var u00: Float32 = 0
    for i in range(3):
        u00 += U[i, 0] * U[i, 0]
    testing.assert_almost_equal(u00, 1.0, atol=1e-5)


# ===----------------------------------------------------------------------===#
# Complex
# ===----------------------------------------------------------------------===#


def test_svd_complex_known_values() raises:
    """Test [[3i, 0], [0, -4]], whose singular values are 4 and 3."""
    var a = la.from_string[CFloat64]("[[3i, 0], [0, -4]]")
    var r = svd(a)
    ref S = r[1]
    testing.assert_almost_equal(S[0], 4.0, atol=1e-14)
    testing.assert_almost_equal(S[1], 3.0, atol=1e-14)
    _check_complex(a, True)


def test_svd_complex_square_tall_and_wide() raises:
    """Test complex matrices of each shape, in both modes."""
    var sq = la.from_string[CFloat64](
        "[[1+2i, 3-1i, 0.5i], [2, 1i, -1+1i], [4-3i, 0, 1]]"
    )
    _check_complex(sq, True)
    _check_complex(sq, False)

    var tall = la.from_string[CFloat64](
        "[[1+2i, 3-1i], [2, 1i], [4-3i, 1], [1i, 2+2i]]"
    )
    _check_complex(tall, True)
    _check_complex(tall, False)

    var wide = la.from_string[CFloat64](
        "[[1+2i, 3-1i, 2, 1i], [4-3i, 1, 1i, 2+2i]]"
    )
    _check_complex(wide, True)
    _check_complex(wide, False)


def test_svd_complex_rank_deficient_and_zero() raises:
    """Test a complex rank-one matrix and a zero matrix."""
    var a = la.from_string[CFloat64]("[[1+1i, 2+2i], [1-1i, 2-2i], [1i, 2i]]")
    _check_complex(a, True)
    var r = svd(a)
    testing.assert_true(r[1][1] < 1e-14)
    _check_complex(la.zeros[CFloat64](2, 3), True)


def test_svd_complex_matches_the_real_embedding() raises:
    """Test that a real matrix held as complex has the real singular values."""
    var re = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    var c = la.from_string[CFloat64]("[[1, 2], [3, 4]]")
    var sr = svd(re)[1].copy()
    var sc = svd(c)[1].copy()
    for i in range(2):
        testing.assert_almost_equal(sr[i], sc[i], atol=1e-13)


def main() raises:
    testing.TestSuite.discover_tests[__functions_in_module()]().run()
