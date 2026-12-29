"""
Tests for `matrix_rank`: full and deficient ranks, rectangular and empty
matrices, the threshold, views, complex and float32 elements.
"""

import std.testing as testing
from std.math import inf, nan

import linamo as la
from linamo.routines.linalg import matrix_rank
from linamo.types.complex import CFloat64


def test_matrix_rank_full() raises:
    """Test that an invertible matrix has full rank."""
    testing.assert_equal(matrix_rank(la.eye[Float64](4)), 4)
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    testing.assert_equal(matrix_rank(a), 2)


def test_matrix_rank_deficient() raises:
    """Test matrices whose rows depend on each other."""
    var a = la.matrix[Float64]([[1.0, 2.0], [2.0, 4.0]])
    testing.assert_equal(matrix_rank(a), 1)
    var b = la.matrix[Float64](
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
    )
    testing.assert_equal(matrix_rank(b), 2)


def test_matrix_rank_of_zeros_is_zero() raises:
    """Test that a zero matrix has rank 0."""
    testing.assert_equal(matrix_rank(la.zeros[Float64](3, 2)), 0)


def test_matrix_rank_rectangular() raises:
    """Test that the rank is at most the smaller dimension, either way up."""
    var a = la.matrix[Float64]([[1.0, 0.0, 2.0], [0.0, 1.0, 3.0]])
    testing.assert_equal(matrix_rank(a), 2)
    testing.assert_equal(matrix_rank(la.transpose(a)), 2)
    var outer = la.matrix[Float64]([[1.0], [2.0], [3.0]]) @ la.matrix[Float64](
        [[4.0, 5.0]]
    )
    testing.assert_equal(matrix_rank(outer), 1)


def test_matrix_rank_empty_is_zero() raises:
    """Test that an empty matrix has rank 0."""
    testing.assert_equal(matrix_rank(la.zeros[Float64](0, 3)), 0)
    testing.assert_equal(matrix_rank(la.zeros[Float64](3, 0)), 0)


def test_matrix_rank_ignores_rounding_error() raises:
    """Test that a product of rank 2 is not counted as rank 3."""
    var left = la.matrix[Float64]([[0.1, 0.7], [0.3, 0.2], [0.9, 0.4]])
    var right = la.matrix[Float64]([[0.3, 0.6, 0.1], [0.8, 0.2, 0.7]])
    testing.assert_equal(matrix_rank(left @ right), 2)


def test_matrix_rank_tol() raises:
    """Test that `tol` moves the line between zero and non-zero."""
    var a = la.matrix[Float64]([[1.0, 0.0], [0.0, 1e-3]])
    testing.assert_equal(matrix_rank(a), 2)
    testing.assert_equal(matrix_rank(a, tol=1e-2), 1)
    testing.assert_equal(matrix_rank(a, tol=2.0), 0)
    testing.assert_equal(matrix_rank(la.zeros[Float64](2, 2), tol=0.0), 0)


def test_matrix_rank_tol_is_strict() raises:
    """Test that a singular value equal to `tol` is not counted."""
    var a = la.matrix[Float64]([[4.0, 0.0], [0.0, 2.0]])
    testing.assert_equal(matrix_rank(a, tol=2.0), 1)


def test_matrix_rank_large_and_small_magnitudes() raises:
    """Test that the default threshold neither overflows nor underflows."""
    var huge = la.matrix[Float64]([[1e308, 0.0], [0.0, 1e308]])
    testing.assert_equal(matrix_rank(huge), 2)
    var huge32 = la.matrix[Float32]([[3e38, 0.0], [0.0, 3e38]])
    testing.assert_equal(matrix_rank(huge32), 2)
    var tiny = la.matrix[Float64]([[1e-300, 0.0], [0.0, 1e-300]])
    testing.assert_equal(matrix_rank(tiny), 2)


def test_matrix_rank_zero_tol_counts_every_non_zero_value() raises:
    """Test that `tol=0.0` is a threshold of zero, not the default."""
    var a = la.matrix[Float64]([[1.0, 0.0], [0.0, 1e-200]])
    testing.assert_equal(matrix_rank(a), 1)
    testing.assert_equal(matrix_rank(a, tol=0.0), 2)


def test_matrix_rank_reads_views() raises:
    """Test a stepped view of a larger matrix."""
    var big = la.matrix[Float64](
        [[1.0, 9.0, 2.0], [7.0, 7.0, 7.0], [2.0, 9.0, 4.0]]
    )
    testing.assert_equal(matrix_rank(big), 3)
    testing.assert_equal(matrix_rank(big[0:3:2, 0:3:2]), 1)


def test_matrix_rank_float32() raises:
    """Test float32 elements, with the default and a given threshold."""
    var a = la.matrix[Float32]([[1.0, 2.0], [2.0, 4.0]])
    testing.assert_equal(matrix_rank(a), 1)
    var b = la.matrix[Float32]([[1.0, 2.0], [3.0, 4.0]])
    testing.assert_equal(matrix_rank(b, tol=Float32(1.0)), 1)


def test_matrix_rank_complex() raises:
    """Test complex elements: a second row that is twice the first."""
    var c = la.from_string[CFloat64]("[[1+2i, 3], [2+4i, 6]]")
    testing.assert_equal(matrix_rank(c), 1)
    var full = la.from_string[CFloat64]("[[1+2i, 3], [0, 4-1i]]")
    testing.assert_equal(matrix_rank(full), 2)
    testing.assert_equal(matrix_rank(full, tol=2.0), 1)


def test_matrix_rank_via_package_alias() raises:
    """Test that `la.matrix_rank` is exported."""
    testing.assert_equal(la.matrix_rank(la.eye[Float64](2)), 2)


def test_matrix_rank_nan_raises() raises:
    """Test that a NaN raises, as `svd` does."""
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    a[0, 0] = nan[DType.float64]()
    with testing.assert_raises(contains="NaN"):
        _ = matrix_rank(a)


def test_matrix_rank_default_threshold() raises:
    """Test the default threshold, `S[0] * max(m, n) * eps`."""
    comptime EPS = 2.220446049250313e-16
    # 2 x 2: the threshold is 2 eps.
    var above = la.matrix[Float64]([[1.0, 0.0], [0.0, 3.0 * EPS]])
    testing.assert_equal(matrix_rank(above), 2)
    var below = la.matrix[Float64]([[1.0, 0.0], [0.0, 1.5 * EPS]])
    testing.assert_equal(matrix_rank(below), 1)
    # 2 x 8: the threshold is 8 eps.
    var wide = la.zeros[Float64](2, 8)
    wide[0, 0] = 1.0
    wide[1, 1] = 3.0 * EPS
    testing.assert_equal(matrix_rank(wide), 1)
    testing.assert_equal(matrix_rank(la.transpose(wide)), 1)
    wide[1, 1] = 9.0 * EPS
    testing.assert_equal(matrix_rank(wide), 2)
    # The threshold scales with the largest singular value.
    testing.assert_equal(matrix_rank(above * 1e10), 2)
    testing.assert_equal(matrix_rank(below * 1e10), 1)


def test_matrix_rank_float32_default_threshold() raises:
    """Test that a float32 matrix uses the float32 machine epsilon."""
    var a = la.matrix[Float32]([[1.0, 0.0], [0.0, 1e-10]])
    testing.assert_equal(matrix_rank(a), 1)
    var b = la.matrix[Float32]([[1.0, 0.0], [0.0, 1e-6]])
    testing.assert_equal(matrix_rank(b), 2)
    var left = la.matrix[Float32]([[0.1, 0.7], [0.3, 0.2], [0.9, 0.4]])
    var right = la.matrix[Float32]([[0.3, 0.6, 0.1], [0.8, 0.2, 0.7]])
    testing.assert_equal(matrix_rank(left @ right), 2)


def test_matrix_rank_complex_rectangular() raises:
    """Test complex matrices that are not square, and a view of one."""
    var tall = la.from_string[CFloat64](
        "[[1+2i, 3-1i], [2, 1i], [4-3i, 1], [1i, 2+2i]]"
    )
    testing.assert_equal(matrix_rank(tall), 2)
    testing.assert_equal(matrix_rank(tall[0:4, 0:1]), 1)
    var one = la.from_string[CFloat64]("[[1+1i, 2+2i], [1-1i, 2-2i], [1i, 2i]]")
    testing.assert_equal(matrix_rank(one), 1)


def test_matrix_rank_infinity_and_complex_nan_raise() raises:
    """Test that an infinity, and a NaN in a complex matrix, raise."""
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    a[1, 1] = inf[DType.float64]()
    with testing.assert_raises(contains="infinity"):
        _ = matrix_rank(a)
    var c = la.from_string[CFloat64]("[[1+2i, 3], [0, 4-1i]]")
    c[1, 0] = CFloat64(nan[DType.float64](), 0.0)
    with testing.assert_raises(contains="NaN"):
        _ = matrix_rank(c)


def main() raises:
    testing.TestSuite.discover_tests[__functions_in_module()]().run()
