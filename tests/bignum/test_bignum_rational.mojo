"""
Tests for matrices of decimo's `Rational`.

Its division is exact, so elimination over it has no rounding error, and every
check below is an equality.
"""

import std.testing as testing
import linamo as la
from linamo import Rational


def _a() raises -> la.Matrix[Rational]:
    return la.matrix[Rational]([[3, 2, 1], [2, 3, 1], [1, 2, 3]])


def test_solve_is_exact() raises:
    var a = _a()
    var b = la.matrix[Rational]([[39], [34], [26]])
    var x = la.solve(a, b)
    var expected = la.from_string[Rational]("[[37/4], [17/4], [11/4]]")
    testing.assert_true(la.all(x == expected))
    testing.assert_true(la.all(a @ x == b))
    var lup = la.lu(a)
    testing.assert_true(la.all(la.solve_lu(lup, b) == expected))


def test_det_lu_and_powers() raises:
    var a = _a()
    testing.assert_true(la.det(a) == Rational(12, 1))
    var lup = la.lu(a)
    var product = lup[0] @ lup[1]
    for i in range(3):
        for j in range(3):
            testing.assert_true(product[i, j] == a[lup[2][i], j])
    testing.assert_true(la.all(a**-2 @ a**2 == la.eye[Rational](3)))


def test_inverse_of_hilbert_in_every_layout() raises:
    """The Hilbert matrix is far too ill-conditioned for `Float64`."""
    var n = 10
    var h = la.zeros[Rational](n, n)
    for i in range(n):
        for j in range(n):
            h[i, j] = Rational(1, i + 2 * j + 1)
    var identity = la.eye[Rational](n)
    testing.assert_true(la.all(la.inv(h) @ h == identity))
    testing.assert_true(la.all(la.inv(la.contiguous(h, "F")) @ h == identity))
    var flipped = h[::-1, ::-1]
    testing.assert_true(la.all(la.inv(flipped) @ flipped == identity))


def test_singular_matrix_raises() raises:
    """In `Float64` the determinant of this matrix is not zero."""
    var a = la.from_string[Rational]("[[1/10, 2/10], [3/10, 6/10]]")
    testing.assert_true(la.det(a) == Rational(0, 1))
    with testing.assert_raises(contains="singular"):
        _ = la.inv(a)


def test_operators() raises:
    var a = la.from_string[Rational]("[[1/2, 1/3], [0.25, -2/6]]")
    testing.assert_true(a[1, 0] == Rational(1, 4))
    testing.assert_true(a[1, 1] == Rational(-1, 3))
    testing.assert_true(la.all(a + a == a * Rational(2, 1)))
    testing.assert_true(la.all(a / Rational(2, 1) + a / Rational(2, 1) == a))
    testing.assert_true(la.all(a.mul(a).div(a) == a))
    testing.assert_true(la.all(-a + a == la.zeros[Rational](2, 2)))
    var b = a.copy()
    b += a
    b /= Rational(2, 1)
    testing.assert_true(la.all(b == a))
    b.view_mut(0, Slice(0, 2)).set(Rational(1, 7))
    testing.assert_true(la.sum(b[0, :]) == Rational(2, 7))


def test_statistics_and_sorting() raises:
    var a = la.from_string[Rational]("[[1/2, 1/3], [1/4, 5/6]]")
    testing.assert_true(la.mean(a) == Rational(23, 48))
    var c = la.matrix[Rational]([[1, 2], [2, 4]])
    testing.assert_true(la.variance(c) == Rational(19, 16))
    testing.assert_true(la.cov(c)[0, 1] == Rational(1, 1))
    var sorted = la.from_string[Rational]("[[1/3, 1/2], [1/4, 5/6]]")
    testing.assert_true(la.all(la.sort(a, 1) == sorted))
    testing.assert_equal(la.argmax(a), 3)
    testing.assert_equal(la.argmin(a), 2)


def main() raises:
    testing.TestSuite.discover_tests[__functions_in_module()]().run()
