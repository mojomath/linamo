"""Arguments and sizes that the other files pass by."""
from std.math import nan
import std.testing as testing
import linamo as la
from linamo import CFloat64
from std.python import Python


def _is[
    T: Copyable & Deinitable & Writable
](a: la.Matrix[T], text: String) raises:
    """Compares the elements, row by row, as text."""
    var out = String("")
    for i in range(a.nrows()):
        for j in range(a.ncols()):
            out += String(a[i, j]) + " "
    testing.assert_equal(out, text + " ")


def test_argsort_along_the_columns() raises:
    var a = la.matrix[Int64]([[3, 1, 2, 9], [1, 1, 3, 8], [2, 0, 1, 7]])
    var order = la.argsort(a, 0)
    testing.assert_equal(order.nrows(), 3)
    testing.assert_equal(order.ncols(), 4)
    _is(order, "1 2 2 2 2 0 0 1 0 1 1 0")
    _is(la.argsort(la.transpose(a), 1), "1 2 0 2 0 1 2 0 1 2 1 0")


def test_lanes_in_reverse() raises:
    var a = la.matrix[Float64]([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    var heads = List[Float64]()
    for col in a.cols[forward=False]():
        heads.append(col[1, 0])
    for col in a[:, 0:2].cols[forward=False]():
        heads.append(col[0, 0])
    for row in a[:, 1:].rows[forward=False]():
        heads.append(row[0, 0])
    testing.assert_equal(heads, [6.0, 5.0, 4.0, 2.0, 1.0, 5.0, 2.0])
    var next = 10.0
    for col in a.cols_mut[forward=False]():
        col[0, 0] = next
        next += 1.0
    for row in a.rows_mut[forward=False]():
        row[0, 2] = next
        next += 1.0
    _is(a, "12.0 11.0 14.0 4.0 5.0 13.0")


def test_any_and_all_of_mixed_long_lanes() raises:
    """A register that holds both a zero and another value."""
    for n in [1, 7, 8, 16, 64, 65, 130]:
        for k in [0, n // 2, n - 1]:
            var a = la.zeros[Float64](2, n)
            a[1, k] = 1.0
            testing.assert_true(la.any(a))
            testing.assert_equal(la.all(a), False)
            _is(la.any(a, 1), "False True")
            testing.assert_true(la.any(la.transpose(a)))
            a.set(1.0)
            testing.assert_true(la.all(a))
            a[0, k] = 0.0
            testing.assert_false(la.all(a))
            _is(la.all(a, 1), "False True")
            a[0, k] = nan[DType.float64]()
            testing.assert_true(la.all(a))  # As in NumPy, a NaN is not zero.


def test_a_negative_exponent_in_any_place() raises:
    var a = la.full[Int64](2, 3, 2)
    for i in range(2):
        for j in range(3):
            var e = la.ones[Int64](2, 3)
            e[i, j] = -1
            with testing.assert_raises(contains="negative power"):
                _ = a.pow(e)


def test_min_and_max_of_numbers_on_one_side_of_zero() raises:
    var high = la.matrix[Int64]([[500, 300], [400, 900]])
    _is(la.min(high, 0), "400 300")
    _is(la.min(high, 1), "300 400")
    var low = high * Int64(-1)
    _is(la.max(low, 0), "-400 -300")
    _is(la.max(low, 1), "-300 -400")
    testing.assert_equal(la.min(high), 300)
    testing.assert_equal(la.max(low), -300)


def test_cumprod_reaches_every_column() raises:
    var a = la.matrix[Float64]([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    _is(la.cumprod(a, 0), "1.0 2.0 3.0 4.0 10.0 18.0")
    _is(la.cumprod(a, 1), "1.0 2.0 6.0 4.0 20.0 120.0")


def test_complex_exponents_print_and_read_back() raises:
    for text in ["1E-3+2i", "1e-3+2E-4i", "-2.5E+2i", "1E+2-1e+3i"]:
        var z = CFloat64.from_string(text)
        testing.assert_true(CFloat64.from_string(String(z)) == z)
    testing.assert_true(CFloat64.from_string("1E-3+2i") == CFloat64(0.001, 2.0))
    testing.assert_true(
        CFloat64.from_string("1E+2-1e+3i") == CFloat64(100.0, -1000.0)
    )


def test_a_thousand_elements_print_whole() raises:
    """The limit itself is still printed in full."""
    testing.assert_equal(
        String(la.zeros[Int64](100, 10)).split("\n").__len__(), 101
    )
    testing.assert_true("..." in String(la.zeros[Int64](143, 7)))


def test_header_names_a_column_stride() raises:
    var a = la.zeros[Float64](2, 6)
    testing.assert_equal(
        String(a[0:1, ::2]).split("\n")[0],
        "MatrixView[float64] 1x3, strides (6, 2)",
    )
    var b = la.zeros[Float64](3, 3)
    testing.assert_equal(
        String(la.broadcast_to(b[:, 0:1], 3, 3)).split("\n")[0],
        "MatrixView[float64] 3x3, strides (3, 0)",
    )


def test_an_empty_matrix_has_no_extreme() raises:
    var a = la.zeros[Float64](0, 3)
    with testing.assert_raises(contains="empty"):
        _ = la.min(a, 0)
    with testing.assert_raises(contains="empty"):
        _ = la.max(a)
    with testing.assert_raises(contains="empty"):
        _ = la.max(a, 1)
    with testing.assert_raises(contains="empty"):
        _ = la.argmin(a)
    with testing.assert_raises(contains="empty"):
        _ = la.argmax(a)
    with testing.assert_raises(contains="empty"):
        _ = la.argmin(a, 0)
    with testing.assert_raises(contains="empty"):
        _ = la.argmax(a, 1)


def test_creation_refuses_bad_arguments() raises:
    with testing.assert_raises(contains="empty list"):
        _ = la.matrix(flat_list=List[Float64](), nrows=0, ncols=0)
    with testing.assert_raises(contains="order"):
        _ = la.matrix(flat_list=[1.0, 2.0], nrows=1, ncols=2, order="A")
    with testing.assert_raises(contains="no matching '['"):
        _ = la.from_string[Float64]("1 2]")
    var np = Python.import_module("numpy")
    with testing.assert_raises(contains="empty"):
        _ = la.from_numpy(np.zeros(0).reshape(0, 3))


def test_operators_that_resemble_each_other() raises:
    """Values for which a wrong operation would give another result."""
    var a = la.matrix[Float64]([[7.0, 9.0], [-5.0, 12.0]])
    var b = la.matrix[Float64]([[2.0, 4.0], [3.0, 5.0]])
    var v = a[:, :]
    _is(a / 2.0, "3.5 4.5 -2.5 6.0")
    _is(v.div(b), "3.5 2.25 -1.6666666666666667 2.4")
    _is(b[:, :].pow(la.full[Float64](2, 2, 3.0)), "8.0 64.0 27.0 125.0")
    var c = a.copy()
    c %= 4.0
    _is(c, "3.0 1.0 3.0 0.0")
    c = a.copy()
    var w = c.view_mut()
    w //= b
    _is(c, "3.0 2.0 -2.0 2.0")
    c = a.copy()
    w = c.view_mut()
    w %= b
    _is(c, "1.0 1.0 1.0 2.0")

    var d = la.from_string[la.Decimal]("[[1, 6], [9, 8]]")
    var e = la.from_string[la.Decimal]("[[2, 3], [9, 5]]")
    _is(d[:, :].div(e), "0.5 2 1 1.6")
    _is(d[:, :] != e, "True True False True")
    _is(d[:, :] == e, "False False True False")


def main() raises:
    testing.TestSuite.discover_tests[__functions_in_module()]().run()
