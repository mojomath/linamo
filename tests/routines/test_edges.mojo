"""Tests of exact boundaries and of arguments that are rarely given."""
import std.testing as testing
import linamo as la
from linamo.routines.mutation import store


def test_scalar_allclose_equal_nan() raises:
    var n = la.full[Float64](2, 2, Float64("nan"))
    testing.assert_true(la.scalar_allclose(n, Float64("nan"), equal_nan=True))
    testing.assert_false(la.scalar_allclose(n, Float64("nan")))


def test_corrcoef_is_never_above_one() raises:
    for _ in range(200):
        var c = la.corrcoef(la.rand[Float64](5, 4))
        testing.assert_true(la.max(c) <= 1.0)


def test_argmax_ties_take_the_first() raises:
    testing.assert_equal(
        la.argmax(la.matrix[Float64]([[1.0, 3.0], [3.0, 3.0]])), 1
    )
    testing.assert_equal(
        la.argmax(la.matrix[Float64]([[3.0, 3.0]]), 1)[0, 0], 0
    )


def test_linspace_ends_exactly() raises:
    for n in range(2, 400):
        var v = la.linspace[Float64](0.1, 0.7, n)
        testing.assert_equal(v[0, v.ncols() - 1], 0.7)


def test_from_string_exact_f_order() raises:
    var m = la.from_string[la.Decimal](
        "1 2 3 4 5 6", nrows=2, ncols=3, order="F"
    )
    testing.assert_equal(String(m[0, 1]), "3")


def test_rand_integers_reach_both_ends() raises:
    var m = la.rand[Int64](20, 20, 0, 3)
    testing.assert_equal(la.min(m), 0)
    testing.assert_equal(la.max(m), 3)


def test_cholesky_rejects_a_zero_pivot() raises:
    with testing.assert_raises():
        _ = la.cholesky(la.matrix[Float64]([[1.0, 1.0], [1.0, 1.0]]))


def test_svd_orthogonal_to_rounding() raises:
    for _ in range(20):
        var a = la.rand[Float64](6, 6)
        var usv = la.svd(a)
        var g = la.transpose(usv[0]) @ usv[0] - la.identity[Float64](6)
        testing.assert_true(la.norm(g) < 1e-14)


def test_complex_issymmetric_rtol() raises:
    var a = la.matrix[la.CFloat64](
        [
            [la.CFloat64(1, 0), la.CFloat64(100, 0)],
            [la.CFloat64(101, 0), la.CFloat64(1, 0)],
        ]
    )
    testing.assert_true(la.issymmetric(a, rtol=0.1))
    testing.assert_false(la.issymmetric(a, rtol=0.001))


def test_store_and_load_stop_at_the_edge() raises:
    var m = la.zeros[Float64](3, 4)
    m.store[2](0, 2, SIMD[DType.float64, 2](1))
    with testing.assert_raises():
        m.store[2](0, 3, SIMD[DType.float64, 2](1))
    with testing.assert_raises():
        _ = m.load[2](0, 3)


def test_a_store_into_a_view_stops_at_the_edge() raises:
    var m = la.zeros[Float64](3, 5)
    var v = m.view_mut(Slice(0, 3), Slice(0, 4))
    with testing.assert_raises():
        store[2](v, 0, 3, SIMD[DType.float64, 2](1))


def test_numpy_int8_round_trip() raises:
    var a = la.matrix[Int8]([[1, -2, 3], [-4, 5, 127]])
    var b = la.from_numpy[Int8](la.to_numpy(a))
    testing.assert_true(la.all(a == b))


def test_print_limits() raises:
    testing.assert_false("…" in la.matrix[Float64]([[0.12345678]]).__str__())
    testing.assert_true("…" in la.matrix[Float64]([[0.123456789]]).__str__())
    # Six rows are printed whole even when the columns are elided.
    var s = la.zeros[Float64](6, 400).__str__()
    testing.assert_equal(s.count(String("\n")), 5)


def test_complex_capital_exponent() raises:
    testing.assert_true(la.CFloat64.from_string("1E+2i") == la.CFloat64(0, 100))
    testing.assert_true(
        la.CFloat64.from_string("1E-2+3i") == la.CFloat64(0.01, 3)
    )


def test_the_helper_rejects() raises:
    var a = la.zeros[Float64](2, 2)
    var b = la.zeros[Float64](2, 2)
    b[1, 1] = 1
    with testing.assert_raises():
        la.assert_matrices_close(a, b)


def test_decimal_variance_ddof() raises:
    var m = la.from_string[la.Decimal]("1 2 3 4")
    testing.assert_equal(String(la.variance(m, ddof=0)), "1.25")
    testing.assert_true(la.variance(m, ddof=1) > la.variance(m, ddof=0))


def test_the_helper_on_values_out_of_range() raises:
    """An infinity matches only itself, and nothing wraps."""
    var inf = Float64("inf")
    var a = la.matrix[Float64]([[1.0, inf]])
    la.assert_matrices_close(a, a)
    with testing.assert_raises():
        la.assert_matrices_close(a, la.matrix[Float64]([[inf, inf]]))
    with testing.assert_raises():
        la.assert_matrices_close(
            la.matrix[Int64]([[Int64.min]]), la.matrix[Int64]([[Int64.max]])
        )
    with testing.assert_raises():
        la.assert_matrices_close(
            la.matrix[Int64]([[1 << 53]]),
            la.matrix[Int64]([[(1 << 53) + 1]]),
            rtol=0,
            atol=0,
        )
    la.assert_matrices_close(
        la.matrix[UInt8]([[1]]), la.matrix[UInt8]([[2]]), atol=2
    )


def test_shapes_out_of_range() raises:
    with testing.assert_raises():
        _ = la.broadcast_to(la.ones[Float64](1, 1), -3, -3)
    var a = la.ones[Float64](2, 8)
    with testing.assert_raises():
        _ = a.load[4](0, Int.max)
    with testing.assert_raises():
        a.store[4](0, Int.max, SIMD[DType.float64, 4](1))


def main() raises:
    testing.TestSuite.discover_tests[__functions_in_module()]().run()
