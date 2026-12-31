"""Tests for values near the end of the range of their type."""
from std.math import isnan
import std.testing as testing
import linamo as la
from linamo import Complex, assert_matrices_close


def test_qr_of_entries_near_the_largest_number() raises:
    """The sums of a reflection must not overflow when R fits."""
    la.seed(4)
    var a = la.rand[Float64](40, 2, 0.5, 1.0)
    var expected = la.qr(a)[1].copy()
    var r = la.qr(a * 1e307)[1].copy()
    assert_matrices_close(r / 1e307, expected, atol=1e-13)
    var x = la.lstsq(a * 1e307, la.ones[Float64](40, 1))
    testing.assert_false(isnan(x[0, 0]))


def test_qr_of_large_half_precision_entries() raises:
    la.seed(5)
    for _ in range(50):
        var a = la.rand[Float16](10, 2, -10000.0, 10000.0)
        var r = la.qr(a)[1].copy()
        var wide = la.qr(a.astype[Float64]())[1].copy()
        for i in range(2):
            for j in range(2):
                testing.assert_true(abs(Float64(r[i, j]) - wide[i, j]) < 300.0)


def test_complex_qr_of_entries_near_the_largest_number() raises:
    la.seed(4)
    var re = la.rand[Float64](40, 2, 0.5, 1.0)
    var data = List[la.CFloat64]()
    for i in range(40):
        for j in range(2):
            data.append(la.CFloat64(re[i, j], re[i, 1 - j] / 2))
    var a = la.Matrix(data^, 40, 2)
    var expected = la.qr(a)[1].copy()
    var r = la.qr(a * la.CFloat64(1e307))[1].copy()
    for i in range(2):
        for j in range(i, 2):
            var got = r[i, j] / la.CFloat64(1e307)
            testing.assert_true((got - expected[i, j]).norm() < 1e-13)


def test_corrcoef_does_not_leave_the_range() raises:
    var half = la.matrix[Float16]([[0, 100], [600, 900], [1200, 1500]])
    testing.assert_almost_equal(
        la.corrcoef(half)[0, 1], Float16(0.99661589), atol=1e-3
    )
    var a = la.matrix[Float32]([[1, 2], [2, 4.5], [3, 5]])
    for scale in [Float32(1e20), Float32(1e-24)]:
        testing.assert_almost_equal(
            la.corrcoef(a * scale)[0, 1], Float32(0.9332565), atol=1e-6
        )


def test_complex_corrcoef_does_not_leave_the_range() raises:
    comptime C = Complex[DType.float32]
    for scale in [Float32(1e20), Float32(1e-24)]:
        var a = la.matrix[C](
            [
                [C(scale), C(2 * scale)],
                [C(2 * scale), C(4.5 * scale)],
                [C(3 * scale), C(5 * scale)],
            ]
        )
        testing.assert_almost_equal(
            la.corrcoef(a)[0, 1].re(), Float32(0.9332565), atol=1e-6
        )


def test_complex_cov_adds_up_in_float64() raises:
    comptime C = Complex[DType.float32]
    la.seed(3)
    var real = la.randn[Float32](200000, 1, 1000.0, 1.0)
    var data = List[C]()
    for i in range(real.nrows()):
        data.append(C(real[i, 0]))
    var c = la.cov(la.Matrix(data^, real.nrows(), 1))
    testing.assert_almost_equal(c[0, 0].re(), la.cov(real)[0, 0], atol=1e-6)


def test_half_precision_mean_of_many_complex_numbers() raises:
    comptime C = Complex[DType.float16]
    var a = la.full[C](70000, 1, C(2, 1))
    testing.assert_equal(la.mean(a).re(), 2)
    testing.assert_equal(la.mean(a).im(), 1)
    testing.assert_equal(la.variance(a).re(), 0)


def test_half_precision_svd() raises:
    var a = la.matrix[Float16](
        [[1, 0, 0], [0, 0.005, 0.005], [0, 0.005, 0.005]]
    )
    var s = la.svd(a)[1].copy()
    testing.assert_almost_equal(s[1], Float16(0.01), atol=1e-4)
    testing.assert_almost_equal(s[2], Float16(0), atol=1e-4)
    testing.assert_equal(la.matrix_rank(a), 2)
    la.seed(1)
    for _ in range(40):
        _ = la.svd(la.randn[Float16](20, 20))


def test_half_precision_complex_svd() raises:
    comptime C = Complex[DType.float16]
    la.seed(2)
    for _ in range(40):
        var re = la.randn[Float16](20, 20)
        var im = la.randn[Float16](20, 20)
        var data = List[C]()
        for i in range(20):
            for j in range(20):
                data.append(C(re[i, j], im[i, j]))
        _ = la.svd(la.Matrix(data^, 20, 20))


def main() raises:
    testing.TestSuite.discover_tests[__functions_in_module()]().run()
