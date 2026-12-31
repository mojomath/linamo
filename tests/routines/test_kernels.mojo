"""
Tests of the vector loops against plain ones.

A vector loop treats the elements that do not fill a register apart, so every
length from 1 to well past the widest step is tried. The plain loops here are
the definition of each routine.
"""

from std.math import inf, isnan, nan
import std.testing as testing

import linamo as la
from linamo import CFloat32, CFloat64
from linamo.routines.math import _matmul_view_simd
from linamo.utils.kernels import add_scaled, at, dot, rotate


def _numbers[d: DType](n: Int, step: Int) -> List[Scalar[d]]:
    """Small whole numbers, which add and multiply without rounding."""
    var out = List[Scalar[d]](capacity=n)
    for i in range(n):
        out.append(Scalar[d]((i * step) % 7) - 3)
    return out^


def _check_kernels[d: DType]() raises:
    for n in range(0, 150):
        var x = _numbers[d](n + 1, 3)
        var y = _numbers[d](n + 1, 5)
        var total = Scalar[d](0)
        for i in range(n):
            total += x[i] * y[i]
        testing.assert_equal(dot(at(x, 0), at(y, 0), n), total)

        var z = y.copy()
        add_scaled(at(z, 0), 2, at(x, 0), n)
        for i in range(n + 1):
            var expected = y[i] + 2 * x[i] if i < n else y[i]
            testing.assert_equal(z[i], expected)

        var p = x.copy()
        var q = y.copy()
        rotate(at(p, 0), at(q, 0), n, 2, 3)
        for i in range(n + 1):
            var inside = i < n
            testing.assert_equal(p[i], 2 * x[i] - 3 * y[i] if inside else x[i])
            testing.assert_equal(q[i], 3 * x[i] + 2 * y[i] if inside else y[i])


def test_kernels_at_every_length() raises:
    _check_kernels[DType.float64]()
    _check_kernels[DType.float32]()
    _check_kernels[DType.int64]()


def _check_reductions[d: DType](v: la.ReadView[Scalar[d], _]) raises:
    """Compares every reduction of `v` with a plain loop."""
    for axis in range(2):
        var lanes = v.ncols() if axis == 0 else v.nrows()
        var length = v.nrows() if axis == 0 else v.ncols()
        var sums = la.sum(v, axis)
        var lows = la.min(v, axis)
        var highs = la.max(v, axis)
        for k in range(lanes):
            var total = Scalar[d](0)
            var low = v[0, k] if axis == 0 else v[k, 0]
            var high = low
            for i in range(length):
                var x = v[i, k] if axis == 0 else v[k, i]
                total += x
                low = x if x < low else low
                high = x if x > high else high
            var at_ = (0, k) if axis == 0 else (k, 0)
            testing.assert_equal(sums[at_[0], at_[1]], total)
            testing.assert_equal(lows[at_[0], at_[1]], low)
            testing.assert_equal(highs[at_[0], at_[1]], high)
    testing.assert_equal(la.sum(v), la.sum(la.sum(v, 0)))
    testing.assert_equal(la.min(v), la.min(la.min(v, 1)))
    testing.assert_equal(la.max(v), la.max(la.max(v, 0)))


def _check_shapes[d: DType]() raises:
    for n in [1, 2, 7, 8, 9, 15, 16, 17, 31, 33, 63, 64, 65, 70]:
        for m in [1, 3, 17]:
            for order in ["C", "F"]:
                var a = la.matrix[Scalar[d]](
                    flat_list=_numbers[d](m * n, 5),
                    nrows=m,
                    ncols=n,
                    order=order,
                )
                _check_reductions[d](a)
                _check_reductions[d](la.transpose(a))
                _check_reductions[d](a[::-1, ::-1])
                _check_reductions[d](a[::2, :])
                _check_reductions[d](a[:, ::2])


def test_reductions_at_every_length_float64() raises:
    _check_shapes[DType.float64]()


def test_reductions_at_every_length_float32() raises:
    _check_shapes[DType.float32]()


def test_reductions_at_every_length_int64() raises:
    _check_shapes[DType.int64]()


def test_a_nan_reaches_the_result_from_every_place() raises:
    """And an infinity is an ordinary value to `min` and `max`."""
    for n in [1, 5, 8, 21, 40]:
        for k in range(n):
            var a = la.ones[Float64](3, n)
            a[1, k] = nan[DType.float64]()
            testing.assert_true(isnan(la.min(a)) and isnan(la.max(a)))
            for j in range(n):
                testing.assert_equal(isnan(la.min(a, 0)[0, j]), j == k)
                testing.assert_equal(isnan(la.max(a, 0)[0, j]), j == k)
            testing.assert_true(isnan(la.max(a, 1)[1, 0]))
    var big = la.full[Float64](2, 20, inf[DType.float64]())
    testing.assert_equal(la.min(big), inf[DType.float64]())
    testing.assert_equal(la.max(-big), -inf[DType.float64]())


def test_reductions_of_bool_and_small_integers() raises:
    var a = la.zeros[UInt8](3, 40)
    a[2, 39] = 200
    testing.assert_equal(la.max(a), 200)
    testing.assert_equal(la.min(a), 0)
    var b = la.full[Int8](1, 33, -5)
    testing.assert_equal(la.max(b), -5)


def test_reductions_of_an_empty_matrix() raises:
    var a = la.zeros[Float64](0, 3)
    testing.assert_equal(la.sum(a), 0.0)
    testing.assert_true(la.all(la.sum(a, 0) == 0.0))
    testing.assert_equal(la.sum(a, 1).size(), 0)
    testing.assert_true(la.all(la.prod(a, 0) == 1.0))
    with testing.assert_raises(contains="empty"):
        _ = la.mean(a, 0)
    testing.assert_equal(la.mean(a, 1).size(), 0)


def test_matmul_at_every_width() raises:
    """The library's own product, which a Mac would not use for floats."""
    for n in [1, 2, 3, 8, 15, 17, 31, 32, 33, 47, 65]:
        var a = la.matrix[Float64](
            flat_list=_numbers[DType.float64](5 * n, 3), nrows=5, ncols=n
        )
        var b = la.matrix[Float64](
            flat_list=_numbers[DType.float64](n * n, 5), nrows=n, ncols=n
        )
        var expected = la.zeros[Float64](5, n)
        for i in range(5):
            for j in range(n):
                for k in range(n):
                    expected[i, j] += a[i, k] * b[k, j]
        var fa = la.contiguous(a, order="F")
        var fb = la.contiguous(b, order="F")
        for product in [
            _matmul_view_simd[use_blas=False](a.view(), b.view()),
            _matmul_view_simd[use_blas=False](a.view(), fb.view()),
            _matmul_view_simd[use_blas=False](fa.view(), b.view()),
            _matmul_view_simd[use_blas=False](fa.view(), fb.view()),
        ]:
            testing.assert_true(la.all(product == expected))


def test_argsort_is_stable_on_a_long_lane() raises:
    var n = 500
    var a = la.matrix[Float64](
        flat_list=_numbers[DType.float64](n, 5), nrows=1, ncols=n
    )
    a[0, 100] = nan[DType.float64]()
    var order = la.argsort(a, 1)
    for k in range(1, n):
        var p = Int(order[0, k - 1])
        var q = Int(order[0, k])
        var x = a[0, p]
        var y = a[0, q]
        testing.assert_true(x < y or (x == y and p < q) or isnan(y))
    testing.assert_equal(Int(order[0, n - 1]), 100)


def test_square_is_the_product() raises:
    var a = la.matrix[Float64]([[0.1, -3.0], [1e200, 7.5]])
    testing.assert_true(la.all(la.pow(a, 2.0) == a.mul(a)))
    var k = la.matrix[Int64]([[3, -4]])
    testing.assert_true(la.all(la.pow(k, 2) == la.matrix[Int64]([[9, 16]])))


# ===----------------------------------------------------------------------===#
# Decompositions
# ===----------------------------------------------------------------------===#


def test_decompositions_past_the_vector_width() raises:
    for n in [1, 2, 9, 17, 34, 41]:
        var a = la.rand[Float64](n, n) + la.eye[Float64](n) * Float64(n)
        var f = la.lu(a)
        ref piv = f[2]
        for i in range(n):
            testing.assert_true(
                la.allclose((f[0] @ f[1])[i, :], a[piv[i], :], atol=1e-11)
            )
        testing.assert_true(
            la.allclose(la.inv(a) @ a, la.eye[Float64](n), atol=1e-11)
        )
        var spd = la.transpose(a) @ a
        var l = la.cholesky(spd)
        testing.assert_true(la.allclose(l @ la.transpose(l), spd, atol=1e-9))
        var tall = la.rand[Float64](n + 5, n)
        var qr = la.qr(tall)
        testing.assert_true(la.allclose(qr[0] @ qr[1], tall, atol=1e-11))
        testing.assert_true(
            la.allclose(
                la.transpose(qr[0]) @ qr[0], la.eye[Float64](n + 5), atol=1e-11
            )
        )


def test_least_squares_with_many_rows() raises:
    """A square matrix with this many rows would take 80 GB."""
    var n = 100_000
    var a = la.ones[Float64](n, 2)
    var b = la.zeros[Float64](n, 1)
    for i in range(n):
        a[i, 1] = Float64(i) / Float64(n)
        b[i, 0] = 3.0 - 2.0 * a[i, 1]
    var x = la.lstsq(a, b)
    testing.assert_almost_equal(x[0, 0], 3.0, atol=1e-10)
    testing.assert_almost_equal(x[1, 0], -2.0, atol=1e-10)

    var z = la.ones[CFloat64](1000, 2)
    var c = la.zeros[CFloat64](1000, 1)
    for i in range(1000):
        z[i, 1] = CFloat64(0, Float64(i) / 1000)
        c[i, 0] = CFloat64(1, 2) + CFloat64(3, 0) * z[i, 1]
    var w = la.lstsq(z, c)
    testing.assert_almost_equal(w[0, 0].im(), 2.0, atol=1e-10)
    testing.assert_almost_equal(w[1, 0].re(), 3.0, atol=1e-10)


def test_a_nan_pivot_reaches_the_result() raises:
    """Skipping it would give a finite, wrong answer."""
    var x = nan[DType.float64]()
    var a = la.matrix[Float64]([[1.0, 2.0], [x, 4.0]])
    testing.assert_true(isnan(la.det(a)))
    var z = la.eye[CFloat64](2)
    z[1, 0] = CFloat64(0, x)
    var d = la.det(z)
    testing.assert_true(isnan(d.re()) or isnan(d.im()))


def test_complex_svd_stays_unitary() raises:
    var n = 40
    var z = la.zeros[CFloat64](n, n)
    var re = la.rand[Float64](n, n)
    var im = la.rand[Float64](n, n)
    for i in range(n):
        for j in range(n):
            z[i, j] = CFloat64(re[i, j], im[i, j])
    var usv = la.svd(z)
    ref vh = usv[2]
    var gap = la.norm(vh @ la.conj_transpose(vh) - la.eye[CFloat64](n), "inf")
    testing.assert_true(gap < 2e-13, msg=String(gap))


def test_narrow_complex_sums_stay_accurate() raises:
    """A million times 0.1 in float32 alone would give 100958."""
    var z = la.full[CFloat32](1000, 1000, CFloat32(0.1, -0.1))
    testing.assert_almost_equal(la.sum(z).re(), 100000.0, rtol=1e-6)
    testing.assert_almost_equal(la.mean(z).im(), -0.1, rtol=1e-6)
    testing.assert_almost_equal(la.sum(z, 0)[0, 7].re(), 100.0, rtol=1e-6)
    z[0, 0] = CFloat32(0.1, 0.9)
    testing.assert_almost_equal(la.variance(z).re(), 1e-6, rtol=1e-3)


def main() raises:
    testing.TestSuite.discover_tests[__functions_in_module()]().run()
