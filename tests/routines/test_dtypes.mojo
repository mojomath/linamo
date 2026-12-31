"""Tests that run the same checks over every element type."""

import std.testing as testing
import linamo as la
from std.python import Python


def _check_interop[dtype: DType]() raises:
    """A matrix keeps its values and its dtype on the way to NumPy and back."""
    var np = Python.import_module("numpy")
    var a = la.zeros[Scalar[dtype]](3, 4)
    for i in range(3):
        for j in range(4):
            a[i, j] = Scalar[dtype](
                (i * 4 + j) % (2 if dtype == DType.bool else 12)
            )
    var f = la.contiguous(a, order="F")
    for arr in [la.to_numpy(a), la.to_numpy(f)]:
        testing.assert_true(Bool(py=arr.dtype == np.dtype(String(dtype))))
        for i in range(3):
            for j in range(4):
                testing.assert_equal(
                    Float64(py=arr[i][j]), Float64(a[i, j]), msg=String(dtype)
                )
        var back = la.from_numpy[Scalar[dtype]](arr)
        testing.assert_true(la.all(back == a), msg=String(dtype))


def test_numpy_round_trip() raises:
    _check_interop[DType.bool]()
    _check_interop[DType.int8]()
    _check_interop[DType.int16]()
    _check_interop[DType.int32]()
    _check_interop[DType.int64]()
    _check_interop[DType.uint8]()
    _check_interop[DType.uint16]()
    _check_interop[DType.uint32]()
    _check_interop[DType.uint64]()
    _check_interop[DType.float16]()
    _check_interop[DType.float32]()
    _check_interop[DType.float64]()


def test_dtype_unknown_to_numpy_raises() raises:
    with testing.assert_raises():
        _ = la.to_numpy(la.ones[Scalar[DType.int128]](2, 2))


def test_float32_reductions_stay_accurate() raises:
    """A running sum in single precision would be off by over a percent."""
    var a = la.full[Float32](1000, 1000, Float32(0.1))
    testing.assert_almost_equal(la.sum(a), Float32(1e5), rtol=1e-6)
    testing.assert_almost_equal(la.mean(a), Float32(0.1), rtol=1e-6)
    testing.assert_almost_equal(la.norm(a), Float32(100), rtol=1e-6)
    testing.assert_almost_equal(la.norm(a, "1"), Float32(100), rtol=1e-6)
    testing.assert_almost_equal(la.mean(a, 0)[0, 7], Float32(0.1), rtol=1e-6)


def test_float32_spread_around_a_large_mean() raises:
    """Values 10000 and 10001 in equal parts have a variance of 0.25."""
    var a = la.zeros[Float32](1000, 200)
    for i in range(1000):
        for j in range(200):
            a[i, j] = Float32(10000 + (i + j) % 2)
    testing.assert_almost_equal(la.mean(a), Float32(10000.5), rtol=1e-7)
    testing.assert_almost_equal(la.variance(a), Float32(0.25), rtol=1e-5)
    testing.assert_almost_equal(la.stddev(a), Float32(0.5), rtol=1e-5)
    var c = la.cov(a)
    testing.assert_almost_equal(c[0, 0], Float32(0.25 * 1000 / 999), rtol=1e-5)
    testing.assert_almost_equal(c[0, 1], Float32(-0.25 * 1000 / 999), rtol=1e-5)


def main() raises:
    testing.TestSuite.discover_tests[__functions_in_module()]().run()
