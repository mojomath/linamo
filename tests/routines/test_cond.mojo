"""
Tests for `cond`: known values, singular and rectangular matrices, views,
complex and float32 elements, NaN and empty input.
"""

import std.testing as testing
from std.math import inf, nan

import linamo as la
from linamo.routines.linalg import cond
from linamo.types.complex import CFloat64


def test_cond_of_the_identity_is_one() raises:
    """Test that an identity matrix has condition number 1."""
    testing.assert_almost_equal(cond(la.eye[Float64](4)), 1.0)


def test_cond_of_a_diagonal_matrix() raises:
    """Test that a diagonal matrix gives its largest entry over its smallest."""
    var a = la.matrix[Float64]([[0.5, 0.0], [0.0, -8.0]])
    testing.assert_almost_equal(cond(a), 16.0)


def test_cond_known_value() raises:
    """Test `[[1, 2], [3, 4]]` against the value NumPy gives."""
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    testing.assert_almost_equal(cond(a), 14.933034373659268, rtol=1e-12)


def test_cond_ignores_scaling() raises:
    """Test that a multiple of the matrix has the same condition number."""
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    testing.assert_almost_equal(cond(a * 1e150), cond(a), rtol=1e-12)
    testing.assert_almost_equal(cond(a * 1e-150), cond(a), rtol=1e-12)


def test_cond_of_a_singular_matrix_is_infinite() raises:
    """Test that a zero singular value gives infinity."""
    testing.assert_equal(cond(la.zeros[Float64](2, 2)), inf[DType.float64]())
    var a = la.matrix[Float64]([[1.0, 0.0], [0.0, 0.0]])
    testing.assert_equal(cond(a), inf[DType.float64]())


def test_cond_of_a_rectangular_matrix() raises:
    """Test that a matrix and its transpose have the same condition number."""
    var a = la.matrix[Float64]([[3.0, 0.0], [0.0, 2.0], [0.0, 0.0]])
    testing.assert_almost_equal(cond(a), 1.5)
    testing.assert_almost_equal(cond(la.transpose(a)), 1.5)


def test_cond_reads_views() raises:
    """Test a stepped view of a larger matrix."""
    var big = la.matrix[Float64](
        [[3.0, 9.0, 0.0], [7.0, 7.0, 7.0], [0.0, 9.0, 2.0]]
    )
    testing.assert_almost_equal(cond(big[0:3:2, 0:3:2]), 1.5)


def test_cond_float32() raises:
    """Test that a float32 matrix gives a float32 result."""
    var a = la.matrix[Float32]([[0.5, 0.0], [0.0, -8.0]])
    var c: Float32 = cond(a)
    testing.assert_almost_equal(c, Float32(16.0))


def test_cond_complex_is_real() raises:
    """Test a complex diagonal matrix: 5 over 2."""
    var c = la.from_string[CFloat64]("[[3+4i, 0], [0, 0-2i]]")
    var got: Float64 = cond(c)
    testing.assert_almost_equal(got, 2.5)


def test_cond_via_package_alias() raises:
    """Test that `la.cond` is exported."""
    testing.assert_almost_equal(la.cond(la.eye[Float64](2)), 1.0)


def test_cond_nan() raises:
    """Test that a NaN gives NaN, real and complex."""
    comptime NAN = nan[DType.float64]()
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    a[0, 1] = NAN
    var got = cond(a)
    testing.assert_true(got != got, "real")
    var c = la.from_string[CFloat64]("[[1+2i, 3], [0, 4-1i]]")
    c[1, 0] = CFloat64(NAN, 0.0)
    var got_complex = cond(c)
    testing.assert_true(got_complex != got_complex, "complex")


def test_cond_infinity_raises() raises:
    """Test that an infinite entry raises, as `svd` does."""
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    a[1, 1] = inf[DType.float64]()
    with testing.assert_raises(contains="infinity"):
        _ = cond(a)


def test_cond_empty_raises() raises:
    """Test that an empty matrix raises."""
    with testing.assert_raises(contains="empty"):
        _ = cond(la.zeros[Float64](0, 3))
    with testing.assert_raises(contains="empty"):
        _ = cond(la.zeros[Float64](3, 0))


def test_cond_complex_rectangular_matches_the_real_embedding() raises:
    """Test a non-square complex matrix against the real matrix it stands for.

    `[[Re, -Im], [Im, Re]]` has the singular values of the complex matrix,
    each twice, so the two condition numbers agree.
    """
    var c = la.from_string[CFloat64]("[[1+2i, 3-1i], [2, 1i], [4-3i, 1]]")
    var embedded = la.zeros[Float64](6, 4)
    for i in range(3):
        for j in range(2):
            embedded[i, j] = c[i, j].re()
            embedded[i, j + 2] = -c[i, j].im()
            embedded[i + 3, j] = c[i, j].im()
            embedded[i + 3, j + 2] = c[i, j].re()
    testing.assert_almost_equal(cond(c), cond(embedded), rtol=1e-12)
    testing.assert_almost_equal(
        cond(la.transpose(c)), cond(embedded), rtol=1e-12
    )
    testing.assert_true(cond(c) > 1.0)


def test_cond_near_singular_is_large_but_finite() raises:
    """Test that only an exact zero singular value gives infinity."""
    var a = la.matrix[Float64]([[1.0, 0.0], [0.0, 1e-200]])
    testing.assert_almost_equal(cond(a), 1e200, rtol=1e-12)


def main() raises:
    testing.TestSuite.discover_tests[__functions_in_module()]().run()
