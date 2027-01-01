"""
Tests for writing through views, and for functions that take them.

A `Matrix` and a writable `MatrixView` have the same methods for writing. A
read-only view has none of them, which `tests/compile_fail` checks.
"""

import std.testing as testing
import linamo as la
from linamo import BInt, CFloat64


def _ones_with_border() raises -> la.Matrix[Float64]:
    """A 4 x 5 matrix of ones, whose inner 2 x 3 block the tests write to."""
    return la.ones[Float64](4, 5)


def _check_border(a: la.Matrix[Float64]) raises:
    """The elements outside the inner block are untouched."""
    for i in range(4):
        for j in range(5):
            if i in (0, 3) or j in (0, 4):
                testing.assert_equal(a[i, j], 1.0)


# ===----------------------------------------------------------------------===#
# Writing methods
# ===----------------------------------------------------------------------===#


def test_set_on_a_view() raises:
    var a = _ones_with_border()
    var w = a.view_mut(Slice(1, 3), Slice(1, 4))
    w.set(2.0)
    testing.assert_equal(la.sum(w), 12.0)
    w.set(la.full[Float64](2, 3, 3.0))
    testing.assert_equal(la.sum(w), 18.0)
    w.set(Slice(0, 1), Slice(0, 2), 0.0)
    testing.assert_equal(la.sum(w), 12.0)
    w.set(Slice(1, 2), Slice(0, 3), la.full[Float64](1, 3, 5.0))
    testing.assert_equal(la.sum(w), 18.0)
    _check_border(a)
    with testing.assert_raises(contains="2x2 source into a 2x3 region"):
        w.set(la.ones[Float64](2, 2))


def test_in_place_operators_on_a_view() raises:
    var a = _ones_with_border()
    var w = a.view_mut(Slice(1, 3), Slice(1, 4))
    var b = la.matrix[Float64]([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    w += b
    testing.assert_equal(a[2, 3], 7.0)
    w -= b
    testing.assert_equal(a[2, 3], 1.0)
    w += 7.0
    w *= 3.0
    w /= 2.0
    w -= 1.0
    testing.assert_equal(a[1, 1], 11.0)
    w //= 2.0
    testing.assert_equal(a[1, 1], 5.0)
    w %= 3.0
    testing.assert_equal(a[1, 1], 2.0)
    w += la.full[Float64](2, 3, 7.0)
    w //= la.full[Float64](2, 3, 2.0)
    testing.assert_equal(a[1, 1], 4.0)
    w %= la.full[Float64](2, 3, 3.0)
    testing.assert_equal(a[1, 1], 1.0)
    _check_border(a)


def test_in_place_operators_on_strided_views() raises:
    """Every second column, and the columns of an F-ordered matrix."""
    var a = la.zeros[Float64](3, 6)
    var w = a.view_mut(Slice(0, 3), Slice(0, 6, 2))
    w += 1.0
    w += la.ones[Float64](3, 3)
    testing.assert_equal(la.sum(a), 18.0)
    testing.assert_equal(a[1, 1], 0.0)
    var f = la.contiguous(la.zeros[Float64](3, 4), order="F")
    for var col in f.cols_mut():
        col += 1.0
    f += la.ones[Float64](3, 4)
    testing.assert_true(la.all(f == 2.0))


def test_writable_rows_and_nested_regions() raises:
    var a = la.zeros[Float64](3, 4)
    var k = 0.0
    for var row in a.rows_mut():
        row += k
        k += 1.0
    testing.assert_equal(a[2, 3], 2.0)
    var w = a.view_mut()
    for var row in w.rows_mut[False]():
        row *= 2.0
    for var col in w.cols_mut():
        col -= 1.0
    testing.assert_equal(a[2, 0], 3.0)
    var inner = w.view_mut(Slice(1, 3), Slice(1, 3)).view_mut(
        Slice(1, 2), Slice(1, 2)
    )
    inner.set(9.0)
    testing.assert_equal(a[2, 2], 9.0)
    w.store[4](0, 0, SIMD[DType.float64, 4](1, 2, 3, 4))
    testing.assert_equal(a[0, 3], 4.0)


def test_writes_keep_other_views_valid() raises:
    var a = la.zeros[Float64](2, 2)
    var v = a[:, :]
    var w = a.view_mut()
    w += 1.0
    w.set(Slice(0, 1), Slice(0, 1), 5.0)
    testing.assert_equal(v[0, 0], 5.0)
    testing.assert_equal(v[1, 1], 1.0)


def test_rows_of_a_writable_view_are_read_only() raises:
    var a = la.zeros[Float64](2, 2)
    var w = a.view_mut()
    for row in w:
        testing.assert_false(row.mut)
    for col in w.cols():
        testing.assert_false(col.mut)
    testing.assert_false(w.view().mut)


def test_elements_that_own_memory() raises:
    var a = la.zeros[BInt](2, 2)
    a.view_mut().set(BInt(10) ** 30)
    a += a.copy()
    a *= BInt(3)
    a -= BInt(1)
    testing.assert_equal(String(a[1, 1]), "5999999999999999999999999999999")
    var z = la.ones[CFloat64](2, 2)
    z /= CFloat64(0, 1)
    testing.assert_true(la.all(z == CFloat64(0, -1)))


# ===----------------------------------------------------------------------===#
# Rows and columns by one index
# ===----------------------------------------------------------------------===#


def test_one_index_and_a_slice() raises:
    var a = la.matrix[Float64]([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    testing.assert_equal(a[1, :].nrows(), 1)
    testing.assert_equal(a[1, 1:][0, 1], 6.0)
    testing.assert_equal(a[:, 2].ncols(), 1)
    testing.assert_equal(a[:, 2][1, 0], 6.0)
    testing.assert_equal((a[0, :] @ la.transpose(a)[:, 1])[0, 0], 32.0)
    var v = a[:, 1:]
    testing.assert_equal(v[1, :][0, 0], 5.0)
    testing.assert_equal(v[:, 1][0, 0], 3.0)
    for i in [-1, 2]:
        with testing.assert_raises(contains="out of bounds"):
            _ = a[i, :]
        with testing.assert_raises(contains="out of bounds"):
            _ = v[:, i]


# ===----------------------------------------------------------------------===#
# Functions that take a matrix or a view
# ===----------------------------------------------------------------------===#


def _gram(a: la.ReadView[Float64, _]) raises -> la.Matrix[Float64]:
    return la.transpose(a) @ a + la.sum(a) + la.max(a)


def _double(var target: la.WriteView[Float64, _]):
    target *= 2.0


def test_read_view_takes_everything() raises:
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    var expected = _gram(a)
    testing.assert_equal(expected[0, 0], 24.0)
    testing.assert_true(la.all(_gram(a[:, :]) == expected))
    testing.assert_true(la.all(_gram(a.view_mut()) == expected))


def test_write_view_writes() raises:
    var a = la.ones[Float64](3, 3)
    _double(a.view_mut(Slice(0, 1), Slice(0, 3)))
    testing.assert_equal(la.sum(a), 12.0)


def test_routines_take_a_writable_view() raises:
    var a = la.matrix[Float64]([[3.0, 1.0], [2.0, 4.0]])
    var w = a.view_mut()
    testing.assert_equal(la.sum(w), 10.0)
    testing.assert_equal(la.mean(w), 2.5)
    testing.assert_equal(la.argmax(w), 3)
    testing.assert_equal(la.sort(w, 1)[0, 0], 1.0)
    testing.assert_equal(la.cumsum(w)[1, 1], 10.0)
    testing.assert_true(la.any(w > 3.0))
    testing.assert_equal(la.diag(w)[1], 4.0)


# ===----------------------------------------------------------------------===#
# Assigning a result to its own operand
# ===----------------------------------------------------------------------===#


def test_assigning_from_a_view_of_itself() raises:
    var a = la.matrix[Float64]([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    a = a[:, 1:] * 2.0
    testing.assert_equal(a[1, 1], 12.0)
    a = la.transpose(a[0:1, :])
    testing.assert_equal(a.nrows(), 2)
    a = 1.0 - a[:, :]
    testing.assert_equal(a[1, 0], -5.0)
    a = la.zeros_like(a[0, :])
    testing.assert_equal(a.size(), 1)


# ===----------------------------------------------------------------------===#
# Every element type
# ===----------------------------------------------------------------------===#


def test_comparison_of_exact_and_complex_matrices() raises:
    var a = la.matrix[BInt]([[1, 2], [3, 4]])
    var b = la.matrix[BInt]([[1, 2], [3, 5]])
    testing.assert_true(la.all(a == a))
    testing.assert_false(la.all(a == b))
    testing.assert_true((a != b)[1, 1])
    testing.assert_true((a[1, :] == BInt(3))[0, 0])
    testing.assert_true(la.any(a[:, :] != b[:, :]))
    var z = la.ones[CFloat64](2, 2)
    testing.assert_true(la.all(z == z[:, :]))
    with testing.assert_raises(contains="different shapes, 2x2 and 1x2"):
        _ = a == a[0, :]


def test_like_and_diag_of_exact_matrices() raises:
    var a = la.matrix[BInt]([[1, 2], [3, 4]])
    testing.assert_true(la.all(la.zeros_like(a) == BInt(0)))
    testing.assert_true(la.all(la.ones_like(a) == BInt(1)))
    testing.assert_true(la.all(la.full_like(a, BInt(7)) == BInt(7)))
    testing.assert_equal(String(la.diag(a[::-1, :])[0]), "3")
    testing.assert_equal(String(la.sum(a, 1)[1, 0]), "7")


def test_scalar_operands_of_named_routines() raises:
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    testing.assert_equal(la.mul(a, 2.0)[1, 1], 8.0)
    testing.assert_equal(la.pow(a[:, :], 2.0)[1, 1], 16.0)
    testing.assert_equal(la.sub(a, 1.0)[0, 0], 0.0)
    testing.assert_true(la.greater(a, 3.0)[1, 1])
    testing.assert_true(la.all(la.isclose(la.div(a, a), 1.0)))


def test_one_element_one_row_one_column() raises:
    var a = la.zeros[Float64](3, 3)
    var w = a.view_mut(Slice(1, 3), Slice(1, 3))
    w.set(1, 0, 4.0)
    w.view_mut(0, Slice(0, 2)).set(2.0)
    w.view_mut(Slice(0, 2), 1).set(3.0)
    a.view_mut(0, Slice(0, 3)).set(5.0)
    a.view_mut(Slice(0, 3), 0).set(6.0)
    var expected = la.matrix[Float64]([[6, 5, 5], [6, 2, 3], [6, 4, 3]])
    testing.assert_true(la.all(a == expected))
    with testing.assert_raises(contains="Index 3"):
        _ = a.view_mut(3, Slice(0, 3))
    with testing.assert_raises(contains="Index 3"):
        a.view_mut().set(0, 3, 1.0)


def _check_number_operators[
    T: la.Numeric & Equatable, //
](var a: la.Matrix[T]) raises:
    var x = a[0, 0].copy()
    var expected = (a + x) * x - x
    var v = a[:, :]
    a += x
    a *= x
    a -= x
    testing.assert_true(la.all(v == expected), "a view sees the new values")


def test_exact_and_complex_in_place_keep_views() raises:
    _check_number_operators(la.matrix[la.BInt]([[2, 3], [4, 5]]))
    _check_number_operators(la.from_string[la.Decimal]("[[2, 3], [4, 5]]"))
    _check_number_operators(la.from_string[la.CFloat64]("[[2+1i, 3], [4, 5]]"))
    var d = la.from_string[la.Decimal]("[[2, 4]]")
    d /= d[0, 0]
    testing.assert_true(d[0, 1] == la.Decimal("2"))


def test_neg_can_be_assigned_to_its_operand() raises:
    var a = la.matrix[Float64]([[1, -2]])
    a = la.neg(a)
    testing.assert_equal(a[0, 1], 2)


def test_set_one_row_or_column() raises:
    var a = la.zeros[Float64](3, 3)
    a.set(0, Slice(0, 3), 1.0)
    a.set(Slice(1, 3), 2, 2.0)
    a.view_mut().set(2, Slice(0, 2), 3.0)
    a.view_mut().set(Slice(1, 2), 0, 4.0)
    var expected = la.matrix[Float64]([[1, 1, 1], [4, 0, 2], [3, 3, 2]])
    testing.assert_true(la.all(a == expected))
    with testing.assert_raises(contains="cannot be negative"):
        a.set(-1, Slice(0, 3), 1.0)
    with testing.assert_raises(contains="Index 3"):
        a.set(3, 0, 1.0)


def test_smallest_step_of_a_slice() raises:
    """`Int.min` cannot be negated, which gave a row outside the buffer."""
    var a = la.ones[Float64](5, 5)
    var v = a.view_mut(Slice(-9, 3, Int.min), Slice(0, 5))
    testing.assert_equal(v.nrows(), 0)


def test_neg_keeps_the_sign_of_zero() raises:
    var a = la.zeros[Float64](1, 2)
    testing.assert_equal(1 / (-a)[0, 0], Float64("-inf"))
    testing.assert_equal(1 / (-a[:, :])[0, 1], Float64("-inf"))
    testing.assert_equal(1 / la.neg(a)[0, 0], Float64("-inf"))


def main() raises:
    testing.TestSuite.discover_tests[__functions_in_module()]().run()
