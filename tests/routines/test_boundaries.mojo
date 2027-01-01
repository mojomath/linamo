"""Tests at the edges of a range, a shape or an overload."""
from std.math import inf, isnan, nan
import std.testing as testing
import linamo as la
from linamo import BInt, CFloat64, Decimal
from linamo.utils.indexing import layout_is_dense, view_fits_buffer


def test_view_fits_buffer_at_the_limits() raises:
    # nrows, ncols, row_stride, col_stride, offset, length
    testing.assert_true(view_fits_buffer(1, 4, 4, 1, 0, 4))
    testing.assert_false(view_fits_buffer(1, 5, 5, 1, 0, 4))
    testing.assert_true(view_fits_buffer(1, 3, 3, -1, 2, 4))
    testing.assert_false(view_fits_buffer(1, 3, 3, -1, 1, 4))
    testing.assert_false(view_fits_buffer(3, 1, -1, 1, 1, 4))


def test_layout_is_dense() raises:
    testing.assert_true(layout_is_dense(2, 3, 3, 1))
    testing.assert_true(layout_is_dense(2, 3, 1, 2))
    testing.assert_false(layout_is_dense(2, 3, 4, 1))
    testing.assert_false(layout_is_dense(2, 3, -3, 1))


def test_operands_with_different_column_counts() raises:
    with testing.assert_raises(contains="2x3 and 2x2"):
        _ = la.ones[Float64](2, 3) + la.ones[Float64](2, 2)


def _minus(acc: Float64, x: Float64) -> Float64:
    return acc * 2 - x


def test_fold_goes_over_a_view() raises:
    var m = la.reshape(la.arange[Float64](0, 24), 6, 4)
    var f = la.contiguous(m, order="F")
    # Column by column over the block [[9, 10], [13, 14]].
    testing.assert_equal(
        la.fold[func=_minus](f[2:4, 1:3], 0.0), -(72 + 52 + 20 + 14)
    )
    testing.assert_equal(
        la.fold[func=_minus](m[2:4, 1:3], 0.0), -(72 + 40 + 26 + 14)
    )
    testing.assert_equal(
        la.fold[func=_minus](m[2:6:2, 1:4:2], 0.0), -(72 + 44 + 34 + 19)
    )


def test_lu_takes_the_largest_pivot() raises:
    var a = la.matrix[Float64]([[1, 0, 0], [3, 1, 0], [2, 0, 1]])
    testing.assert_equal(la.lu(a)[2][0], 1)
    var d = la.from_string[Decimal]("[[1, 2], [-5, 3]]")
    testing.assert_equal(la.lu(d)[2][0], 1)


def test_complex_cholesky_rejects_a_zero_pivot() raises:
    with testing.assert_raises(contains="positive-definite"):
        _ = la.cholesky(la.ones[CFloat64](2, 2))


def test_qr_keeps_a_nan_below_a_zero() raises:
    var x = nan[DType.float64]()
    var a = la.matrix[Float64]([[0.0], [x]])
    testing.assert_true(isnan(la.qr(a)[1][0, 0]))
    var z = la.zeros[CFloat64](2, 1)
    z[1, 0] = CFloat64(x, 0)
    testing.assert_true(isnan(la.qr(z)[1][0, 0].re()))


def test_svd_of_columns_of_very_different_size() raises:
    var s = la.svd(la.matrix[Float64]([[1e-155, 1.0], [1e-153, 0.0]]))[1].copy()
    testing.assert_almost_equal(s[0], 1.0, atol=0.0, rtol=1e-15)
    testing.assert_almost_equal(s[1], 1e-153, atol=0.0, rtol=1e-12)


def test_lstsq_with_one_row_too_few() raises:
    with testing.assert_raises(contains="at least as many rows"):
        _ = la.lstsq(la.ones[Float64](2, 3), la.ones[Float64](2, 1))


def test_min_and_max_of_infinities_along_an_axis() raises:
    var big = la.full[Float64](2, 20, inf[DType.float64]())
    for axis in range(2):
        testing.assert_true(la.all(la.min(big, axis) == inf[DType.float64]()))
        testing.assert_true(la.all(la.max(-big, axis) == -inf[DType.float64]()))


def test_integer_pow_with_a_zero_exponent() raises:
    var a = la.matrix[Int64]([[3, 2]])
    testing.assert_true(
        la.all(
            la.pow(a, la.matrix[Int64]([[0, 3]])) == la.matrix[Int64]([[1, 8]])
        )
    )


def test_isclose_arguments() raises:
    var a = la.reshape(la.arange[Float64](0, 6), 2, 3)
    var f = la.contiguous(a, order="F")
    testing.assert_true(la.all(la.isclose(a, f)))
    testing.assert_true(la.all(la.isclose(f, a)))
    testing.assert_true(la.allclose(la.full[Float64](1, 2, 0.3), 0.0, atol=0.5))
    var n = la.full[Float64](2, 4, nan[DType.float64]())
    testing.assert_true(
        la.all(la.isclose(n[:, ::2], nan[DType.float64](), equal_nan=True))
    )


def test_exact_stddev_along_an_axis_uses_ddof() raises:
    var a = la.from_string[Decimal]("[[1], [2], [3]]")
    testing.assert_equal(String(la.stddev(a, 0, ddof=1)[0, 0]), "1")


def test_index_checks_on_matrix_and_view() raises:
    var a = la.ones[Float64](2, 5)
    var v = a[:, 1:4]
    for i in [-1, 5]:
        with testing.assert_raises(contains="out of bounds"):
            _ = a[:, i]
        with testing.assert_raises(contains="out of bounds"):
            _ = v[i, :]
    testing.assert_equal(v.load[2](1, 1)[1], 1.0)
    with testing.assert_raises(contains="past the end"):
        _ = v.load[2](1, 2)


def test_comparisons_at_equality() raises:
    var a = la.matrix[Float64]([[1.0, 2.0, 3.0]])
    var b = la.matrix[Float64]([[2.0, 2.0, 2.0]])
    # The expected masks of <, <=, >, >=.
    var lt = la.matrix[la.bool_]([[True, False, False]])
    var le = la.matrix[la.bool_]([[True, True, False]])
    var gt = la.matrix[la.bool_]([[False, False, True]])
    var ge = la.matrix[la.bool_]([[False, True, True]])
    testing.assert_true(la.all((a < b) == lt) and la.all((a < 2.0) == lt))
    testing.assert_true(la.all((a <= b) == le) and la.all((a <= 2.0) == le))
    testing.assert_true(la.all((a > b) == gt) and la.all((a > 2.0) == gt))
    testing.assert_true(la.all((a >= b) == ge) and la.all((a >= 2.0) == ge))
    var v = a[:, :]
    testing.assert_true(la.all((v < b) == lt) and la.all((v < 2.0) == lt))
    testing.assert_true(la.all((v <= b) == le) and la.all((v <= 2.0) == le))
    testing.assert_true(la.all((v > b) == gt) and la.all((v > 2.0) == gt))
    testing.assert_true(la.all((v >= b) == ge) and la.all((v >= 2.0) == ge))


def test_exact_in_place_operators_on_a_view() raises:
    var a = la.full[BInt](2, 2, BInt(10))
    var w = a.view_mut(Slice(0, 1), Slice(0, 2))
    w += la.full[BInt](1, 2, BInt(5))
    w -= la.full[BInt](1, 2, BInt(1))
    w += BInt(4)
    w -= BInt(2)
    w *= BInt(3)
    testing.assert_equal(String(a[0, 1]), "48")
    testing.assert_equal(String(a[1, 1]), "10")
    var z = la.ones[CFloat64](1, 2)
    var y = z.view_mut()
    y /= CFloat64(0, 1)
    testing.assert_true(la.all(z == CFloat64(0, -1)))


def test_the_helper_compares_shapes() raises:
    with testing.assert_raises(contains="shape mismatch"):
        la.assert_matrices_close(la.ones[Float64](2, 2), la.ones[Float64](2, 3))


def test_complex_v_has_unit_rows() raises:
    la.seed(5)
    var n = 40
    var worst = 0.0
    for _ in range(5):
        var z = la.zeros[CFloat64](n, n)
        var re = la.rand[Float64](n, n)
        var im = la.rand[Float64](n, n)
        for i in range(n):
            for j in range(n):
                z[i, j] = CFloat64(re[i, j], im[i, j])
        var usv = la.svd(z)
        for k in range(n):
            var s = 0.0
            for j in range(n):
                s += usv[2][k, j].squared_norm()
            worst = max(worst, abs(s - 1))
    testing.assert_true(worst < 2e-15, msg=String(worst))


def test_zero_step_is_refused() raises:
    var a = la.ones[Float64](3, 3)
    with testing.assert_raises(contains="step of a slice is zero"):
        _ = a[::0, :]
    with testing.assert_raises(contains="step of a slice is zero"):
        a.set(Slice(0, 3), Slice(0, 3, 0), 1.0)


def test_one_row_takes_any_row_stride() raises:
    testing.assert_true(view_fits_buffer(1, 2, Int.MIN, 1, 0, 2))
    var a = la.matrix[Float64]([[1, 2], [3, 4], [5, 6]])
    testing.assert_equal(a[:: 1 << 62, :].to_matrix()[0, 1], 2)


def test_index_error_names_index_and_size() raises:
    var a = la.ones[Float64](2, 3)
    with testing.assert_raises(
        contains="Index -1 is out of bounds for an axis of size 2"
    ):
        _ = a[-1, 0]
    with testing.assert_raises(
        contains="Index 3 is out of bounds for an axis of size 3"
    ):
        a[0, 3] = 1.0


def test_random_refuses_a_negative_shape() raises:
    with testing.assert_raises(contains="cannot be negative"):
        _ = la.rand[Float64](-1, 2)
    with testing.assert_raises(contains="cannot be negative"):
        _ = la.randn[Float64](2, -1)


def test_trace_of_a_rectangle_raises() raises:
    with testing.assert_raises(contains="2x3"):
        _ = la.trace(la.ones[Float64](2, 3))


def test_from_string_refuses_text_that_is_not_a_matrix() raises:
    var cases = [
        ("[[1, , 3], [4, 5]]", "missing before a comma"),
        ("[, 1]", "missing before a comma"),
        ("[[1, 2], 9, [3]]", "beside a row"),
        ("[[1, 2], [3, 4], 5, 6]", "beside a row"),
        ("[1, [2, 3]]", "beside a row"),
        ("[1, 2], [3, 4]", "text after the matrix"),
        ("[1, 2] 3", "text after the matrix"),
        ("[[]]", "no elements"),
        ("[[1, 2], []]", "no elements"),
        ("[]", "No elements"),
        ("", "No elements"),
        ("[1;2]", "Cannot parse '1;2'"),
    ]
    for entry in cases:
        with testing.assert_raises(contains=entry[1]):
            _ = la.from_string[Float64](entry[0])
        with testing.assert_raises(contains=entry[1]):
            _ = la.from_string[BInt](entry[0])


def test_from_string_accepts_spaces_and_line_breaks() raises:
    var expected = la.matrix[Float64]([[1, 2], [3, 4]])
    for text in [
        "[[1, 2], [3, 4]]",
        "[[1 2]\n [3 4]]",
        " [ [1 ,2] , [3, 4 ] ] ",
        "[[1, 2,], [3, 4],]",
    ]:
        testing.assert_true(la.all(la.from_string[Float64](text) == expected))
    testing.assert_equal(la.from_string[Float64]("1 2 3").ncols(), 3)


def main() raises:
    testing.TestSuite.discover_tests[__functions_in_module()]().run()
