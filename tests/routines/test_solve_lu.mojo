"""
Tests for `solve_lu`: solving from the factors of `lu`, over every element
family, and the checks on the factors it is given.
"""

import std.testing as testing

import linamo as la
from linamo.routines.linalg import lu, solve, solve_lu
from linamo.types.complex import CFloat64
from linamo.utils.test_utils import assert_matrices_close


def _a() raises -> la.Matrix[Float64]:
    # Needs a row swap: the largest entry of column 0 is in row 2.
    return la.matrix[Float64](
        [[1.0, 2.0, 3.0], [2.0, 5.0, 3.0], [4.0, 0.0, 8.0]]
    )


# ===----------------------------------------------------------------------===#
# Agreement with `solve`
# ===----------------------------------------------------------------------===#


def test_solve_lu_matches_solve() raises:
    """Test that one factorisation solves several right-hand sides."""
    var a = _a()
    var f = lu(a)
    var b1 = la.matrix[Float64]([[1.0], [2.0], [3.0]])
    var b2 = la.matrix[Float64]([[-4.0], [0.5], [9.0]])
    assert_matrices_close(solve_lu(f, b1), solve(a, b1), atol=1e-12)
    assert_matrices_close(solve_lu(f, b2), solve(a, b2), atol=1e-12)


def test_solve_lu_several_columns() raises:
    """Test an `n x k` right-hand side, and that `A @ x` gives it back."""
    var a = _a()
    var b = la.matrix[Float64]([[1.0, 0.0], [0.0, 1.0], [2.0, -3.0]])
    var x = solve_lu(lu(a), b)
    testing.assert_equal(x.nrows(), 3)
    testing.assert_equal(x.ncols(), 2)
    assert_matrices_close(a @ x, b, atol=1e-12)


def test_solve_lu_reads_factors_in_any_layout() raises:
    """Test F-order factors and a strided right-hand side."""
    var a = _a()
    var f = lu(a)
    var g = (
        la.contiguous(f[0], order="F"),
        la.contiguous(f[1], order="F"),
        f[2].copy(),
    )
    var wide = la.matrix[Float64](
        [[1.0, 9.0, 2.0], [3.0, 9.0, 4.0], [5.0, 9.0, 6.0]]
    )
    var b = wide[:, 0:3:2]
    assert_matrices_close(solve_lu(g, b), solve(a, b), atol=1e-12)


def test_solve_lu_via_package_alias() raises:
    """Test that `solve_lu` resolves as `la.solve_lu`."""
    var a = _a()
    var b = la.matrix[Float64]([[1.0], [2.0], [3.0]])
    assert_matrices_close(la.solve_lu(la.lu(a), b), solve(a, b), atol=1e-12)


# ===----------------------------------------------------------------------===#
# Element types
# ===----------------------------------------------------------------------===#


def test_solve_lu_decimal_is_exact() raises:
    """Test that a `Decimal` system is solved exactly."""
    var a = la.from_string[la.Decimal]("[[2, 1], [1, 3]]")
    var b = la.from_string[la.Decimal]("[[3], [5]]")
    var x = solve_lu(lu(a), b)
    # 2x + y = 3, x + 3y = 5  =>  x = 0.8, y = 1.4
    testing.assert_equal(String(x[0, 0]), "0.8")
    testing.assert_equal(String(x[1, 0]), "1.4")


def test_solve_lu_complex() raises:
    """Test that a complex system agrees with `solve`."""
    var a = la.from_string[CFloat64]("[[1, 2i], [3, 4-1i]]")
    var b = la.from_string[CFloat64]("[[1+1i], [2]]")
    var got = solve_lu(lu(a), b)
    var want = solve(a, b)
    for i in range(2):
        testing.assert_almost_equal(got[i, 0].re(), want[i, 0].re())
        testing.assert_almost_equal(got[i, 0].im(), want[i, 0].im())


# ===----------------------------------------------------------------------===#
# Errors
# ===----------------------------------------------------------------------===#


def test_solve_lu_singular_raises() raises:
    """Test that a zero on U's diagonal raises."""
    var a = la.matrix[Float64]([[1.0, 2.0], [2.0, 4.0]])
    var b = la.matrix[Float64]([[1.0], [2.0]])
    with testing.assert_raises(contains="singular"):
        _ = solve_lu(lu(a), b)


def test_solve_lu_wrong_rows_in_b_raises() raises:
    """Test that b with the wrong number of rows raises."""
    var b = la.matrix[Float64]([[1.0], [2.0]])
    with testing.assert_raises(contains="do not match"):
        _ = solve_lu(lu(_a()), b)


def test_solve_lu_bad_permutation_raises() raises:
    """Test that P must be a permutation of 0..n-1."""
    var f = lu(_a())
    var b = la.matrix[Float64]([[1.0], [2.0], [3.0]])
    var repeated: List[Int] = [0, 0, 1]
    var g = (f[0].copy(), f[1].copy(), repeated^)
    with testing.assert_raises(contains="permutation"):
        _ = solve_lu(g, b)
    var out_of_range: List[Int] = [0, 1, 3]
    var h = (f[0].copy(), f[1].copy(), out_of_range^)
    with testing.assert_raises(contains="permutation"):
        _ = solve_lu(h, b)


def test_solve_lu_mismatched_factors_raise() raises:
    """Test that L and U must be square and of one size."""
    var f = lu(_a())
    var b = la.matrix[Float64]([[1.0], [2.0], [3.0]])
    var g = (la.eye[Float64](2), f[1].copy(), f[2].copy())
    with testing.assert_raises(contains="square and of one size"):
        _ = solve_lu(g, b)


def main() raises:
    testing.TestSuite.discover_tests[__functions_in_module()]().run()
