"""`rowvar`, `ddof` and the axes of the statistics over the other elements.

`Decimal`, `Dec128`, `Rational` and complex matrices do not share their code
with the floating-point ones. The expected numbers were worked out by hand, and
are exact in every type.
"""
import std.testing as testing
import linamo as la
from decimo import Numeric, Rootable


def _matrix[T: Numeric & la.Parsable](text: String) raises -> la.Matrix[T]:
    return la.from_string[T](text)


def _equal[
    T: Numeric & la.Parsable & Equatable
](got: la.Matrix[T], text: String) raises:
    var want = la.from_string[T](text)
    testing.assert_equal(got.nrows(), want.nrows())
    testing.assert_equal(got.ncols(), want.ncols())
    for i in range(want.nrows()):
        for j in range(want.ncols()):
            testing.assert_true(
                got[i, j] == want[i, j],
                msg=String(got[i, j], " is not ", want[i, j]),
            )


def _check_moments[T: Numeric & la.Parsable & Equatable]() raises:
    # Three observations of two variables.
    var a = _matrix[T]("[[1, 3], [5, 9], [6, 3]]")
    _equal(la.mean(a, 0), "[[4, 5]]")
    _equal(la.mean(a, 1), "[[2], [7], [4.5]]")
    _equal(la.variance(a, 0, ddof=1), "[[7, 12]]")
    _equal(la.variance(a, 1), "[[1], [4], [2.25]]")
    _equal(la.cov(a), "[[7, 3], [3, 12]]")
    _equal(la.cov(la.transpose(a), rowvar=True), "[[7, 3], [3, 12]]")
    _equal(
        la.cov(a, rowvar=True, ddof=0),
        "[[1, 2, -1.5], [2, 4, -3], [-1.5, -3, 2.25]]",
    )
    # The same through a view that has steps and runs backwards.
    var wide = la.zeros[T](6, 5)
    wide.set(Slice(None, None, -2), Slice(0, 4, 3), a)
    var v = wide[::-2, 0:4:3]
    _equal(la.cov(v), "[[7, 3], [3, 12]]")
    _equal(la.variance(v, 0, ddof=1), "[[7, 12]]")
    with testing.assert_raises(contains="degrees of freedom"):
        _ = la.cov(a, ddof=3)
    with testing.assert_raises(contains="degrees of freedom"):
        _ = la.variance(a, 1, ddof=2)
    with testing.assert_raises(contains="empty"):
        _ = la.mean(la.zeros[T](0, 2))


def test_moments() raises:
    _check_moments[la.Decimal]()
    _check_moments[la.Dec128]()
    _check_moments[la.Rational]()
    _check_moments[la.CFloat64]()
    _check_moments[la.CFloat32]()


def _check_roots[T: Numeric & la.Parsable & Equatable & Rootable]() raises:
    # The columns have a sample variance of 16 and 36.
    var a = _matrix[T]("[[1, 2], [5, 8], [9, 14]]")
    _equal(la.stddev(a, 0, ddof=1), "[[4, 6]]")
    _equal(la.stddev(la.transpose(a), 1, ddof=1), "[[4], [6]]")
    _equal(la.corrcoef(a), "[[1, 1], [1, 1]]")
    # Rows with a sample variance of 1, 4 and 4. The first two rise together,
    # and the third falls.
    var b = _matrix[T]("[[1, 2, 3], [5, 7, 9], [6, 4, 2]]")
    _equal(la.corrcoef(b, rowvar=True), "[[1, 1, -1], [1, 1, -1], [-1, -1, 1]]")
    with testing.assert_raises(contains="degrees of freedom"):
        _ = la.corrcoef(a[0:1, :])


def test_roots() raises:
    _check_roots[la.Decimal]()
    _check_roots[la.Dec128]()
    _check_roots[la.CFloat64]()
    _check_roots[la.CFloat32]()


def test_opposite_variables_correlate_at_minus_one() raises:
    """Rounding must not take the quotient below -1 either."""
    la.seed(3)
    for _ in range(300):
        var x = la.rand[Float64](5, 1)
        var a = la.zeros[Float64](5, 2)
        a.set(Slice(0, 5), Slice(0, 1), x)
        a.set(Slice(0, 5), Slice(1, 2), x * -3.7)
        var r = la.corrcoef(a)[0, 1]
        testing.assert_true(r >= -1.0)
        testing.assert_almost_equal(r, -1.0, atol=1e-12)


def main() raises:
    testing.TestSuite.discover_tests[__functions_in_module()]().run()
