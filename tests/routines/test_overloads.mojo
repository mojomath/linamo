"""Calls the overloads that no other test reaches.

The compiler checks the body of a generic function only when something calls
it, so an overload that no test calls can be broken without a sign.
"""
import std.testing as testing
import linamo as la
from linamo import BInt, CFloat64, Decimal


def _exact(text: String) raises -> la.Matrix[BInt]:
    return la.from_string[BInt](text)


def _is[
    T: Copyable & Deinitable & Writable
](a: la.Matrix[T], text: String) raises:
    """Compares the elements, row by row, as text."""
    var out = String("")
    for i in range(a.nrows()):
        for j in range(a.ncols()):
            out += String(a[i, j]) + " "
    testing.assert_equal(out, text + " ")


def test_exact_operators_of_a_matrix() raises:
    var a = _exact("[[6, 8]]")
    var d = la.from_string[Decimal]("[[1, 4]]")
    _is(a - BInt(1), "5 7")
    _is(a.mul(BInt(2)), "12 16")
    _is(BInt(1) + a, "7 9")
    _is(d.div(Decimal("2")), "0.5 2")
    _is(d / Decimal("2"), "0.5 2")
    _is(Decimal("2") / d, "2 0.5")
    a += BInt(1)
    a -= _exact("[[1, 1]]")
    _is(a, "6 8")
    testing.assert_false(Bool((a != BInt(6))[0, 0]))
    testing.assert_true(Bool((a != BInt(6))[0, 1]))
    _is(la.stddev(la.from_string[Decimal]("[[1, 3], [5, 5]]"), 1), "1 0")


def test_exact_operators_of_a_view() raises:
    var m = _exact("[[0, 0, 0], [0, 6, 8], [0, 1, 2]]")
    var v = m[1:3, 1:3]
    var b = _exact("[[1, 2], [3, 4]]")
    _is(v + BInt(1), "7 9 2 3")
    _is(v - b, "5 6 -2 -2")
    _is(v - BInt(1), "5 7 0 1")
    _is(v * b, "30 44 7 10")
    _is(v @ b, "30 44 7 10")
    _is(v * BInt(2), "12 16 2 4")
    _is(v.mul(b), "6 16 3 8")
    _is(v.mul(BInt(2)), "12 16 2 4")
    _is(-v, "-6 -8 -1 -2")
    _is(BInt(1) + v, "7 9 2 3")
    _is(BInt(2) * v, "12 16 2 4")
    _is(BInt(1) - v, "-5 -7 0 -1")
    testing.assert_true(la.all(v == m[1:3, 1:3]))
    testing.assert_true(Bool((v == BInt(6))[0, 0]))
    testing.assert_true(Bool((v != BInt(6))[0, 1]))
    var d = la.from_string[Decimal]("[[1, 4]]")
    var e = d[:, :]
    _is(e.div(Decimal("2")), "0.5 2")
    _is(e / Decimal("2"), "0.5 2")
    _is(Decimal("2") / e, "2 0.5")


def test_exact_in_place_operators_of_a_view() raises:
    var a = _exact("[[1, 2, 3], [4, 5, 6]]")
    var w = a.view_mut(Slice(0, 2), Slice(0, 2)).view_mut()
    w += _exact("[[1, 1], [1, 1]]")
    w -= _exact("[[2, 2], [2, 2]]")
    w += BInt(5)
    w -= BInt(1)
    w *= BInt(2)
    _is(a, "8 10 3 14 16 6")
    var z = la.ones[CFloat64](1, 2)
    z.view_mut().__itruediv__(CFloat64(0, 1))
    testing.assert_true(la.all(z == CFloat64(0, -1)))


def test_float_operators() raises:
    var a = la.matrix[Float64]([[5.0, 7.0]])
    var v = a[:, :]
    _is(a - 1.0, "4.0 6.0")
    _is(a // 2.0, "2.0 3.0")
    _is(v - 1.0, "4.0 6.0")
    _is(-v, "-5.0 -7.0")
    _is(v.mul(2.0), "10.0 14.0")
    _is(v.div(2.0), "2.5 3.5")
    _is(v / 2.0, "2.5 3.5")
    _is(v % 4.0, "1.0 3.0")
    _is(1.0 + v, "6.0 8.0")
    _is(2.0 * v, "10.0 14.0")
    _is(35.0 / v, "7.0 5.0")
    _is(la.neg(a), "-5.0 -7.0")
    _is(la.cumprod(a), "5.0 35.0")
    _is(la.greater_equal(a, 7.0), "False True")
    _is(la.less_equal(a, 5.0), "True False")
    _is(la.not_equal(a, 5.0), "False True")
    _is(a >= 7.0, "False True")
    _is(a <= 5.0, "True False")
    _is(a != 5.0, "False True")
    _is(v >= 7.0, "False True")
    _is(v <= 5.0, "True False")
    _is(v == 5.0, "True False")
    _is(v != 5.0, "False True")


def test_the_rest() raises:
    var a = la.matrix[Float64]([[1.0, 0.0], [0.0, 0.0], [3.0, 4.0]])
    _is(la.any(a, 0), "True True")
    _is(la.any(a, 1), "True False True")
    _is(a.to_matrix(), "1.0 0.0 0.0 0.0 3.0 4.0")
    testing.assert_equal(len(a.rows()), 3)
    testing.assert_equal(len(a[:, :].cols()), 2)
    var firsts = List[Float64]()
    for row in a.__reversed__():
        firsts.append(row[0, 0])
    for row in a[1:3, :].__reversed__():
        firsts.append(row[0, 0])
    testing.assert_equal(firsts, [3.0, 0.0, 1.0, 3.0, 0.0])
    testing.assert_equal(a[2:3, :].__str__(), "[[ 3.0  4.0 ]]")
    var z = la.matrix[CFloat64]([[CFloat64(1, 2), CFloat64(3, 4)]])
    _is(z[:, 0:2].conj_transpose(), "1.0-2.0i 3.0-4.0i")
    testing.assert_true(a.is_row_contiguous() and not a.is_col_contiguous())
    var f = la.contiguous(a, order="F")
    testing.assert_true(f.is_col_contiguous() and not f.is_row_contiguous())
    la.seed()


def test_static_matrix() raises:
    var s = la.smatrix[2, 2]([[1.0, 2.0], [3.0, 4.0]])
    testing.assert_equal((s * s)[1, 0], 15.0)
    testing.assert_equal(s.mul(s)[1, 0], 9.0)
    testing.assert_equal(s.div(s)[1, 0], 1.0)
    testing.assert_true(s.is_c_contiguous())
    testing.assert_true(s.is_row_contiguous())
    testing.assert_false(s.is_f_contiguous() or s.is_col_contiguous())
    testing.assert_equal(s.__str__(), "[[ 1.0  2.0 ]\n [ 3.0  4.0 ]]")


def main() raises:
    testing.TestSuite.discover_tests[__functions_in_module()]().run()
