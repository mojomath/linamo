"""Tests of the same problem at very small, ordinary and very large scales."""

import std.testing as testing
import linamo as la
from linamo import CFloat32, CFloat64, Complex


def _check_least_squares[dtype: DType](scale: Float64, tol: Float64) raises:
    """`qr` and `lstsq` do not depend on the scale of the matrix."""
    var s = Scalar[dtype](scale)
    var what = String(dtype, " at ", scale)
    var plain = la.matrix[Scalar[dtype]]([[1, 2], [3, 4], [5, 7], [2, 1]])
    var b = la.matrix[Scalar[dtype]]([[1], [2], [3], [5]])
    var a = plain * s
    var q_r = la.qr(a)
    testing.assert_equal(q_r[1][1, 0], 0, msg=what)
    var back = q_r[0] @ q_r[1]
    var x = la.lstsq(a, b)
    var expected = la.lstsq(plain, b)
    for j in range(2):
        for i in range(4):
            testing.assert_almost_equal(
                Float64(back[i, j] / s),
                Float64(plain[i, j]),
                rtol=tol,
                msg=what,
            )
        testing.assert_almost_equal(
            Float64(x[j, 0] * s), Float64(expected[j, 0]), rtol=tol, msg=what
        )


def test_least_squares_at_every_scale() raises:
    for scale in [1e-200, 1.0, 1e200]:
        _check_least_squares[DType.float64](scale, 1e-12)
    for scale in [1e-25, 1.0, 1e25]:
        _check_least_squares[DType.float32](scale, 1e-4)


def _check_division[d: DType](scale: Float64, tol: Float64) raises:
    """`(1 + 2i) / (3 + 4i)` is `0.44 + 0.08i`, and `|3 + 4i|` is 5."""
    var s = Scalar[d](scale)
    var z = Complex[d](3 * s, 4 * s)
    var q = Complex[d](s, 2 * s) / z
    testing.assert_almost_equal(Float64(q.re()), 0.44, rtol=tol)
    testing.assert_almost_equal(Float64(q.im()), 0.08, rtol=tol)
    testing.assert_almost_equal(Float64(z.norm() / s), 5.0, rtol=tol)


def test_complex_division_at_every_scale() raises:
    for scale in [1e-300, 1e-170, 1.0, 1e154, 1e300]:
        _check_division[DType.float64](scale, 1e-14)
    for scale in [1e-36, 1e-24, 1.0, 1e19, 1e36]:
        _check_division[DType.float32](scale, 1e-6)
    with testing.assert_raises(contains="Division by zero"):
        _ = CFloat64(1, 0) / CFloat64(0, 0)


def test_complex_division_near_the_largest_value() raises:
    var q = CFloat64(1e308, 0) / CFloat64(0.49, 0.49)
    testing.assert_almost_equal(q.re(), 1e308 / 0.98, rtol=1e-14)
    testing.assert_almost_equal(q.im(), -1e308 / 0.98, rtol=1e-14)


def test_complex_qr_at_every_scale() raises:
    var plain = la.matrix[CFloat64](
        [
            [CFloat64(1, 1), CFloat64(0, 2)],
            [CFloat64(2, 0), CFloat64(3, -1)],
            [CFloat64(0, 1), CFloat64(1, 4)],
        ]
    )
    for scale in [1e-200, 1.0, 1e200]:
        var a = plain * CFloat64(scale, 0)
        var q, r = la.qr(a)
        testing.assert_equal(r[1, 0].norm(), 0)
        var back = q @ r
        for i in range(3):
            for j in range(2):
                var error = back[i, j] / CFloat64(scale, 0) - plain[i, j]
                testing.assert_almost_equal(error.norm(), 0, atol=1e-13)


def test_norm_and_stddev_of_narrow_types() raises:
    """Squares that overflow the element type are taken in a wider one."""
    testing.assert_equal(la.norm(la.matrix[Float32]([[1e25]])), Float32(1e25))
    testing.assert_equal(la.norm(la.matrix[Float32]([[1e-25]])), Float32(1e-25))
    testing.assert_equal(
        la.norm(la.matrix[Float16]([[300, 400]])), Float16(500)
    )
    testing.assert_equal(
        la.stddev(la.matrix[Float16]([[0, 600]])), Float16(300)
    )


def test_svd_stays_orthogonal_on_a_larger_matrix() raises:
    la.seed(3)
    var a = la.rand[Float64](100, 100)
    var usv = la.svd(a)
    ref vh = usv[2]
    var error = la.norm(vh @ la.transpose(vh) - la.identity[Float64](100))
    testing.assert_true(error < 6e-14)


def test_complex_solve_of_a_tiny_matrix() raises:
    var a = la.matrix[CFloat64](
        [
            [CFloat64(2e-170, 0), CFloat64(0, 1e-170)],
            [CFloat64(1e-170, 0), CFloat64(3e-170, 0)],
        ]
    )
    var x = la.solve(a, a)
    testing.assert_almost_equal(x[0, 0].re(), 1.0, atol=1e-14)
    testing.assert_almost_equal(x[0, 1].norm(), 0.0, atol=1e-14)


def test_det_with_partial_products_out_of_range() raises:
    var big_first = la.diag[Float64]([1e200, 1e200, 1e-200, 1e-200])
    var small_first = la.diag[Float64]([1e-200, 1e-200, 1e200, 1e200])
    testing.assert_almost_equal(la.det(big_first), 1.0, rtol=1e-14)
    testing.assert_almost_equal(la.det(small_first), 1.0, rtol=1e-14)
    var values = [1e200, 1e200, 1e-200, 1e-200]
    var z = la.zeros[CFloat64](4, 4)
    for i in range(4):
        z[i, i] = CFloat64(0, values[i])
    testing.assert_almost_equal(la.det(z).re(), 1.0, rtol=1e-14)


def test_lu_keeps_a_nan() raises:
    var nan = Float64("nan")
    var d = la.det(la.matrix[Float64]([[0.0, 1.0], [nan, 1.0]]))
    testing.assert_true(d != d)
    var z = la.zeros[CFloat64](2, 2)
    z[0, 1] = CFloat64(1, 0)
    z[1, 0] = CFloat64(nan, 0)
    z[1, 1] = CFloat64(1, 0)
    testing.assert_true(la.det(z).re() != la.det(z).re())


def test_lstsq_refuses_dependent_columns() raises:
    var b = la.matrix[Float64]([[1.0], [2.0], [4.0]])
    var cases = [
        la.matrix[Float64]([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]]),
        la.matrix[Float64]([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]),
        la.matrix[Float64]([[0.1, 0.3], [0.2, 0.6], [0.7, 2.1]]) * 1e-150,
    ]
    for a in cases:
        with testing.assert_raises(contains="full column rank"):
            _ = la.lstsq(a, b)
    var c = la.matrix[CFloat64](
        [[CFloat64(1, 1), CFloat64(0, 2)], [CFloat64(2, 0), CFloat64(2, 2)]]
    )
    with testing.assert_raises(contains="full column rank"):
        _ = la.lstsq(c, c)


def test_lstsq_accepts_tall_matrices_in_narrow_types() raises:
    var a = la.zeros[Float16](1100, 1) + Float16(1)
    var x = la.lstsq(a, a)
    testing.assert_almost_equal(x[0, 0], Float16(1), atol=0.1)


def main() raises:
    testing.TestSuite.discover_tests[__functions_in_module()]().run()
