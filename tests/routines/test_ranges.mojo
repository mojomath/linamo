"""
Tests for results that fit their type while a step on the way does not.
"""

from std.math import isfinite, isnan
import std.testing as testing
import linamo as la
from linamo import CFloat32, CFloat64, Complex

comptime CFloat16 = Complex[DType.float16]


def _data() raises -> la.Matrix[Float64]:
    return la.matrix[Float64]([[1, 2], [2, 4.5], [3, 5]])


def test_corrcoef_does_not_depend_on_the_scale() raises:
    var r = la.corrcoef(_data())[0, 1]
    for s in [1e-300, 1e-200, 1e-160, 1e154, 1e200, 1e307]:
        testing.assert_almost_equal(la.corrcoef(_data() * s)[0, 1], r)
        var z = la.zeros[CFloat64](3, 2)
        for i in range(3):
            for j in range(2):
                z[i, j] = CFloat64(_data()[i, j] * s)
        testing.assert_almost_equal(la.corrcoef(z)[0, 1].re(), r)
        testing.assert_almost_equal(
            la.corrcoef(z.transpose(), rowvar=True)[0, 1].re(), r
        )
    # Variables of very different scales.
    var b = la.matrix[Float64]([[1e200, 1], [2e200, 2], [4e200, 7]])
    var c = la.matrix[Float64]([[1, 1], [2, 2], [4, 7]])
    testing.assert_almost_equal(la.corrcoef(b)[0, 1], la.corrcoef(c)[0, 1])


def test_corrcoef_of_a_constant_or_a_nan() raises:
    var constant = la.matrix[Float64]([[1, 2], [1, 3], [1, 5]])
    testing.assert_true(isnan(la.corrcoef(constant)[0, 1]))
    testing.assert_almost_equal(la.corrcoef(constant)[1, 1], 1)
    var broken = _data()
    broken[1, 0] = Float64("nan")
    testing.assert_true(isnan(la.corrcoef(broken)[0, 1]))


def _check_complex_stddev[d: DType](scale: Float64) raises:
    var real = la.zeros[Scalar[d]](4, 1)
    var z = la.zeros[Complex[d]](4, 1)
    var values = [1.0, 2.0, 4.0, 9.0]
    for i in range(4):
        real[i, 0] = Scalar[d](values[i] * scale)
        z[i, 0] = Complex[d](real[i, 0])
    testing.assert_equal(la.stddev(z).re(), la.stddev(real))
    testing.assert_equal(la.stddev(z, 0)[0, 0].re(), la.stddev(real))


def test_stddev_of_narrow_complex_elements() raises:
    _check_complex_stddev[DType.float16](100)
    _check_complex_stddev[DType.float16](1e-4)
    _check_complex_stddev[DType.float32](1e20)
    _check_complex_stddev[DType.float32](1e-24)


def test_mean_of_large_narrow_complex_elements() raises:
    var z = la.full[CFloat32](2, 2, CFloat32(2e38))
    testing.assert_equal(la.mean(z).re(), 2e38)


def test_rank_of_a_long_half_precision_matrix() raises:
    var a = la.ones[Float16](1100, 1)
    testing.assert_equal(la.matrix_rank(a), 1)
    testing.assert_almost_equal((la.pinv(a) @ a)[0, 0], 1, atol=0.01)


def test_solve_in_half_precision_with_a_large_solution() raises:
    """`U[i, j] * x[j]` leaves the range although A, b and x fit."""
    var a = la.matrix[Float16]([[1, 5], [0, 1]])
    var b = la.matrix[Float16]([[60000], [20000]])
    var x = la.solve(a, b)
    testing.assert_equal(x[0, 0], -40000)
    testing.assert_equal(x[1, 0], 20000)
    var factors = la.lu(a)
    testing.assert_equal(la.solve_lu(factors, b)[0, 0], -40000)
    testing.assert_true(isfinite(la.inv(a)[0, 1]))


def test_256_bit_integers() raises:
    var a = la.matrix[Int256]([[1, 2, 3], [4, 5, 6]])
    testing.assert_true(la.sum(a) == 21)
    testing.assert_true(la.max(a) == 6)
    testing.assert_true(la.sum(a, 0)[0, 2] == 9)
    testing.assert_true((a + a)[1, 2] == 12)
    testing.assert_true((a @ a.transpose())[0, 0] == 14)
    testing.assert_true(la.all(a == a))


def test_shapes_whose_size_in_bytes_overflows() raises:
    var a = la.ones[Float64](1, 1)
    with testing.assert_raises(contains="too large"):
        _ = la.broadcast_to(a, 2**61, 1)
    with testing.assert_raises(contains="too large"):
        _ = la.resize(a, 2**61, 1)
    with testing.assert_raises(contains="too large"):
        _ = la.rand[Float64](2**61, 1)
    with testing.assert_raises(contains="too large"):
        _ = la.linspace[Float64](0.0, 1.0, 2**61)
    with testing.assert_raises(contains="too long"):
        _ = la.arange[Float64](0.0, 2.0**61)


def test_argmin_and_argmax_name_themselves() raises:
    var a = la.ones[Float64](2, 2)
    with testing.assert_raises(contains="argmin()"):
        _ = la.argmin(a, 2)
    with testing.assert_raises(contains="argmax()"):
        _ = la.argmax(a, 2)


def main() raises:
    testing.TestSuite.discover_tests[__functions_in_module()]().run()
