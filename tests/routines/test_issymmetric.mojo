"""
Tests for `issymmetric`: exact and tolerant tests, NaN and infinities, every
element family, views, and the non-square error.
"""

import std.testing as testing
from std.math import inf, nan

import linamo as la
from linamo.routines.linalg import issymmetric
from linamo.types.complex import CFloat64


def _sym() raises -> la.Matrix[Float64]:
    return la.matrix[Float64](
        [[1.0, 2.0, 3.0], [2.0, 5.0, 6.0], [3.0, 6.0, 9.0]]
    )


# ===----------------------------------------------------------------------===#
# Exact and tolerant tests
# ===----------------------------------------------------------------------===#


def test_issymmetric_exact() raises:
    """Test a symmetric matrix and one entry off."""
    var a = _sym()
    testing.assert_true(issymmetric(a))
    a[2, 0] = 3.5
    testing.assert_false(issymmetric(a))


def test_issymmetric_atol() raises:
    """Test that `atol` admits a small absolute difference."""
    var a = _sym()
    a[1, 0] = 2.0 + 1e-9
    testing.assert_false(issymmetric(a))
    testing.assert_true(issymmetric(a, atol=1e-8))
    testing.assert_false(issymmetric(a, atol=1e-10))


def test_issymmetric_rtol() raises:
    """Test that `rtol` scales with the size of the entry."""
    var a = la.matrix[Float64]([[0.0, 1000.0], [1000.001, 0.0]])
    testing.assert_true(issymmetric(a, rtol=1e-5))
    testing.assert_false(issymmetric(a, rtol=1e-7))


def test_issymmetric_rounding_from_arithmetic() raises:
    """Test the case tolerances exist for: `M S M^T` after rounding.

    `S` is symmetric, so `M S M^T` is too on paper, but its two triangles are
    summed in different orders and round differently. (`A^T A` would not do:
    its entries `[i, j]` and `[j, i]` add the same products in the same order
    and come out identical.)
    """
    la.seed(3)
    var m = la.rand[Float64](6, 6)
    var s0 = la.rand[Float64](6, 6)
    var s = s0 + la.transpose(s0)
    var x = m @ s @ la.transpose(m)
    testing.assert_true(issymmetric(s))
    testing.assert_false(issymmetric(x))
    testing.assert_true(issymmetric(x, atol=1e-12))


# ===----------------------------------------------------------------------===#
# NaN, infinities and the edges
# ===----------------------------------------------------------------------===#


def test_issymmetric_nan_off_diagonal_is_not_symmetric() raises:
    """Test that a NaN pair never matches, even with a tolerance."""
    comptime NAN = nan[DType.float64]()
    var a = la.matrix[Float64]([[1.0, NAN], [NAN, 2.0]])
    testing.assert_false(issymmetric(a))
    testing.assert_false(issymmetric(a, atol=1.0))


def test_issymmetric_nan_on_diagonal_is_ignored() raises:
    """Test that a NaN on the diagonal faces only itself."""
    var a = la.matrix[Float64]([[nan[DType.float64](), 2.0], [2.0, 1.0]])
    testing.assert_true(issymmetric(a))


def test_issymmetric_equal_infinities_match() raises:
    """Test that equal infinities match, with or without a tolerance."""
    comptime INF = inf[DType.float64]()
    var a = la.matrix[Float64]([[1.0, INF], [INF, 2.0]])
    testing.assert_true(issymmetric(a))
    testing.assert_true(issymmetric(a, atol=1e-8))
    var b = la.matrix[Float64]([[1.0, INF], [-INF, 2.0]])
    testing.assert_false(issymmetric(b, atol=1e-8))


def test_issymmetric_empty_and_one_by_one() raises:
    """Test that 0 x 0 and 1 x 1 matrices are symmetric."""
    testing.assert_true(issymmetric(la.zeros[Float64](0, 0)))
    testing.assert_true(issymmetric(la.matrix[Float64]([[7.0]])))


def test_issymmetric_non_square_raises() raises:
    """Test that a non-square matrix raises, as in SciPy."""
    with testing.assert_raises(contains="square"):
        _ = issymmetric(la.zeros[Float64](2, 3))


def test_issymmetric_reads_views() raises:
    """Test a strided sub-view and a transpose."""
    var big = la.matrix[Float64](
        [[1.0, 0.0, 2.0], [0.0, 0.0, 0.0], [2.0, 0.0, 3.0]]
    )
    testing.assert_true(issymmetric(big[0:3:2, 0:3:2]))
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    testing.assert_false(issymmetric(la.transpose(a)))


def test_issymmetric_via_package_alias() raises:
    """Test that `issymmetric` resolves as `la.issymmetric`."""
    testing.assert_true(la.issymmetric(_sym()))


# ===----------------------------------------------------------------------===#
# Element types
# ===----------------------------------------------------------------------===#


def test_issymmetric_integer_and_mask() raises:
    """Test an integer matrix and a boolean mask."""
    var i = la.matrix[Int32]([[1, 5], [5, 1]])
    testing.assert_true(issymmetric(i))
    var mask = _sym() > 2.0
    testing.assert_true(issymmetric(mask))


def test_issymmetric_complex_is_not_hermitian() raises:
    """Test that complex symmetry uses the plain transpose."""
    var s = la.from_string[CFloat64]("[[1, 3i], [3i, 2]]")
    var h = la.from_string[CFloat64]("[[1, 3i], [-3i, 2]]")
    testing.assert_true(issymmetric(s))
    testing.assert_false(issymmetric(h))


def test_issymmetric_complex_tolerance() raises:
    """Test that a complex tolerance applies to the magnitude of the gap."""
    var s = la.from_string[CFloat64]("[[1, 3i], [0.000001+3i, 2]]")
    testing.assert_false(issymmetric(s))
    testing.assert_true(issymmetric(s, atol=1e-5))


def test_issymmetric_decimal() raises:
    """Test that a `Decimal` matrix is compared exactly."""
    var d = la.from_string[la.Decimal]("[[0.1, 0.2], [0.2, 0.3]]")
    testing.assert_true(issymmetric(d))
    var e = la.from_string[la.Decimal]("[[0.1, 0.2], [0.2000001, 0.3]]")
    testing.assert_false(issymmetric(e))


def main() raises:
    testing.TestSuite.discover_tests[__functions_in_module()]().run()
