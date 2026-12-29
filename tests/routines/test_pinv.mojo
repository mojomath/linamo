"""
Tests for `pinv`: the four Moore-Penrose conditions, agreement with `inv` and
`lstsq`, rank-deficient, rectangular and empty matrices, the cutoff, views,
complex and float32 elements.
"""

import std.testing as testing
from std.math import inf, nan

import linamo as la
from linamo.routines.linalg import pinv
from linamo.types.complex import CFloat64
from linamo.utils.test_utils import assert_matrices_close


def _assert_moore_penrose(
    a: la.Matrix[Float64], p: la.Matrix[Float64], msg: String
) raises:
    """Asserts the four conditions that define the pseudo-inverse."""
    assert_matrices_close(a @ p @ a, a.copy(), msg + ": A P A = A")
    assert_matrices_close(p @ a @ p, p.copy(), msg + ": P A P = P")
    var ap = a @ p
    assert_matrices_close(la.transpose(ap).copy(), ap, msg + ": A P symmetric")
    var pa = p @ a
    assert_matrices_close(la.transpose(pa).copy(), pa, msg + ": P A symmetric")


def test_pinv_of_an_invertible_matrix_is_its_inverse() raises:
    """Test that `pinv` agrees with `inv` on a square, invertible matrix."""
    var a = la.matrix[Float64]([[4.0, 7.0], [2.0, 6.0]])
    assert_matrices_close(pinv(a), la.inv(a))
    assert_matrices_close(a @ pinv(a), la.eye[Float64](2))


def test_pinv_shape_is_transposed() raises:
    """Test that an `m x n` matrix gives an `n x m` pseudo-inverse."""
    var p = pinv(la.zeros[Float64](2, 5))
    testing.assert_equal(p.nrows(), 5)
    testing.assert_equal(p.ncols(), 2)


def test_pinv_tall_matrix() raises:
    """Test a tall matrix of full column rank: P A is the identity."""
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    var p = pinv(a)
    _assert_moore_penrose(a, p, "tall")
    assert_matrices_close(p @ a, la.eye[Float64](2))


def test_pinv_wide_matrix() raises:
    """Test a wide matrix of full row rank: A P is the identity."""
    var a = la.matrix[Float64]([[1.0, 2.0, 3.0], [4.0, 5.0, 7.0]])
    var p = pinv(a)
    _assert_moore_penrose(a, p, "wide")
    assert_matrices_close(a @ p, la.eye[Float64](2))


def test_pinv_rank_deficient() raises:
    """Test a singular matrix, where `inv` raises and `pinv` does not."""
    var a = la.matrix[Float64]([[1.0, 2.0], [2.0, 4.0]])
    var p = pinv(a)
    assert_matrices_close(p, la.matrix[Float64]([[0.04, 0.08], [0.08, 0.16]]))
    _assert_moore_penrose(a, p, "rank 1")


def test_pinv_of_zeros_is_zeros() raises:
    """Test that a zero matrix gives a zero matrix of the transposed shape."""
    var p = pinv(la.zeros[Float64](2, 3))
    assert_matrices_close(p, la.zeros[Float64](3, 2))


def test_pinv_matches_lstsq() raises:
    """Test that `pinv(A) @ b` is the least-squares solution."""
    var a = la.matrix[Float64]([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0]])
    var b = la.matrix[Float64]([[6.0], [5.0], [7.0], [10.0]])
    assert_matrices_close(pinv(a) @ b, la.lstsq(a, b))


def test_pinv_gives_the_shortest_solution() raises:
    """Test an underdetermined system: x + y = 2 has shortest solution (1, 1).
    """
    var a = la.matrix[Float64]([[1.0, 1.0]])
    var b = la.matrix[Float64]([[2.0]])
    assert_matrices_close(pinv(a) @ b, la.matrix[Float64]([[1.0], [1.0]]))


def test_pinv_rcond() raises:
    """Test that `rcond` drops the singular values below the cutoff."""
    var a = la.matrix[Float64]([[2.0, 0.0], [0.0, 1e-3]])
    assert_matrices_close(pinv(a), la.matrix[Float64]([[0.5, 0.0], [0.0, 1e3]]))
    assert_matrices_close(
        pinv(a, rcond=1e-2), la.matrix[Float64]([[0.5, 0.0], [0.0, 0.0]])
    )


def test_pinv_reads_views() raises:
    """Test a stepped view and a column-major matrix."""
    var big = la.matrix[Float64](
        [[4.0, 9.0, 7.0], [7.0, 7.0, 7.0], [2.0, 9.0, 6.0]]
    )
    var want = la.matrix[Float64]([[0.6, -0.7], [-0.2, 0.4]])
    assert_matrices_close(pinv(big[0:3:2, 0:3:2]), want)
    var f = la.contiguous(
        la.matrix[Float64]([[4.0, 7.0], [2.0, 6.0]]), order="F"
    )
    assert_matrices_close(pinv(f), want)


def test_pinv_float32() raises:
    """Test that a float32 matrix gives a float32 pseudo-inverse."""
    var a = la.matrix[Float32]([[2.0, 0.0], [0.0, 4.0]])
    var p: la.Matrix[Float32] = pinv(a)
    testing.assert_almost_equal(p[0, 0], Float32(0.5))
    testing.assert_almost_equal(p[1, 1], Float32(0.25))
    testing.assert_almost_equal(p[0, 1], Float32(0.0))


def test_pinv_complex() raises:
    """Test a complex matrix: P A is the identity and A P is Hermitian."""
    var c = la.from_string[CFloat64]("[[1+2i, 3], [0, 4-1i], [1, 1i]]")
    var p = pinv(c)
    testing.assert_equal(p.nrows(), 2)
    testing.assert_equal(p.ncols(), 3)
    var pa = p @ c
    for i in range(2):
        for j in range(2):
            var want = 1.0 if i == j else 0.0
            testing.assert_almost_equal(pa[i, j].re(), want, atol=1e-12)
            testing.assert_almost_equal(pa[i, j].im(), 0.0, atol=1e-12)
    var ap = c @ p
    for i in range(3):
        for j in range(3):
            testing.assert_almost_equal(
                ap[i, j].re(), ap[j, i].re(), atol=1e-12
            )
            testing.assert_almost_equal(
                ap[i, j].im(), -ap[j, i].im(), atol=1e-12
            )


def test_pinv_empty() raises:
    """Test that an empty matrix gives an empty matrix, transposed."""
    var p = pinv(la.zeros[Float64](0, 3))
    testing.assert_equal(p.nrows(), 3)
    testing.assert_equal(p.ncols(), 0)


def test_pinv_via_package_alias() raises:
    """Test that `la.pinv` is exported."""
    assert_matrices_close(la.pinv(la.eye[Float64](2)), la.eye[Float64](2))


def test_pinv_nan_raises() raises:
    """Test that a NaN raises, as `svd` does."""
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    a[1, 0] = nan[DType.float64]()
    with testing.assert_raises(contains="NaN"):
        _ = pinv(a)


def test_pinv_rcond_is_relative_to_the_largest_singular_value() raises:
    """Test that the cutoff is `rcond * S[0]`, not `rcond` itself."""
    var a = la.matrix[Float64]([[100.0, 0.0], [0.0, 1.0]])
    assert_matrices_close(
        pinv(a, rcond=0.05), la.matrix[Float64]([[0.01, 0.0], [0.0, 0.0]])
    )
    assert_matrices_close(
        pinv(a, rcond=0.005), la.matrix[Float64]([[0.01, 0.0], [0.0, 1.0]])
    )


def test_pinv_default_cutoff() raises:
    """Test the default cutoff, `max(m, n) * eps` times the largest value."""
    comptime EPS = 2.220446049250313e-16
    # 2 x 2: the cutoff is 2 eps.
    var kept = pinv(la.matrix[Float64]([[1.0, 0.0], [0.0, 3.0 * EPS]]))
    testing.assert_almost_equal(kept[1, 1], 1.0 / (3.0 * EPS), rtol=1e-12)
    var dropped = pinv(la.matrix[Float64]([[1.0, 0.0], [0.0, 1.5 * EPS]]))
    testing.assert_equal(dropped[1, 1], 0.0)
    # 2 x 8: the cutoff is 8 eps, so the same value is now dropped.
    var wide = la.zeros[Float64](2, 8)
    wide[0, 0] = 1.0
    wide[1, 1] = 3.0 * EPS
    testing.assert_equal(pinv(wide)[1, 1], 0.0)
    wide[1, 1] = 9.0 * EPS
    testing.assert_almost_equal(pinv(wide)[1, 1], 1.0 / (9.0 * EPS), rtol=1e-12)


def test_pinv_float32_default_cutoff() raises:
    """Test that a float32 matrix uses the float32 machine epsilon."""
    var a = la.matrix[Float32]([[1.0, 0.0], [0.0, 1e-10]])
    testing.assert_equal(pinv(a)[1, 1], Float32(0.0))
    var b = la.matrix[Float32]([[1.0, 0.0], [0.0, 1e-6]])
    testing.assert_almost_equal(pinv(b)[1, 1], Float32(1e6), rtol=1e-5)


def test_pinv_complex_rank_deficient() raises:
    """Test a complex matrix of rank 1 against the defining conditions."""
    var c = la.from_string[CFloat64]("[[1+2i, 3], [2+4i, 6], [1i, 0]]")
    var d = la.from_string[CFloat64]("[[1+2i, 3], [2+4i, 6]]")
    for round in range(2):
        var a = c.copy() if round == 0 else d.copy()
        var p = pinv(a)
        var apa = a @ p @ a
        var pap = p @ a @ p
        for i in range(a.nrows()):
            for j in range(a.ncols()):
                testing.assert_almost_equal(
                    apa[i, j].re(), a[i, j].re(), atol=1e-12
                )
                testing.assert_almost_equal(
                    apa[i, j].im(), a[i, j].im(), atol=1e-12
                )
                testing.assert_almost_equal(
                    pap[j, i].re(), p[j, i].re(), atol=1e-12
                )
                testing.assert_almost_equal(
                    pap[j, i].im(), p[j, i].im(), atol=1e-12
                )
    # The singular matrix has a bounded pseudo-inverse: no reciprocal of a
    # rounding-size singular value.
    var pd = pinv(d)
    for i in range(2):
        for j in range(2):
            testing.assert_true(pd[i, j].norm() < 1.0)


def test_pinv_complex_rcond() raises:
    """Test that `rcond` drops a small singular value of a complex matrix."""
    var c = la.from_string[CFloat64]("[[0+100i, 0], [0, 1]]")
    var kept = pinv(c)
    testing.assert_almost_equal(kept[1, 1].re(), 1.0)
    testing.assert_almost_equal(kept[0, 0].im(), -0.01)
    var dropped = pinv(c, rcond=0.05)
    testing.assert_equal(dropped[1, 1].re(), 0.0)
    testing.assert_almost_equal(dropped[0, 0].im(), -0.01)


def test_pinv_infinity_and_complex_nan_raise() raises:
    """Test that an infinity, and a NaN in a complex matrix, raise."""
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    a[0, 1] = inf[DType.float64]()
    with testing.assert_raises(contains="infinity"):
        _ = pinv(a)
    var c = la.from_string[CFloat64]("[[1+2i, 3], [0, 4-1i]]")
    c[0, 0] = CFloat64(1.0, nan[DType.float64]())
    with testing.assert_raises(contains="NaN"):
        _ = pinv(c)


def main() raises:
    testing.TestSuite.discover_tests[__functions_in_module()]().run()
