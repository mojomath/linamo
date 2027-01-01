"""The arithmetic of `StaticMatrix`, compared with that of `Matrix`.

The buffer is padded to a power of two in each dimension. A 2 x 2 matrix has no
padding, so it cannot show a wrong stride.
"""
import std.testing as testing
import linamo as la


def _same[
    d: DType
](got: la.Matrix[Scalar[d]], want: la.Matrix[Scalar[d]], what: String) raises:
    testing.assert_equal(got.nrows(), want.nrows(), msg=what)
    testing.assert_equal(got.ncols(), want.ncols(), msg=what)
    for i in range(want.nrows()):
        for j in range(want.ncols()):
            testing.assert_equal(got[i, j], want[i, j], msg=what)


def _numbers[d: DType](n: Int, step: Int) -> List[Scalar[d]]:
    var out = List[Scalar[d]](capacity=n)
    for i in range(n):
        out.append(Scalar[d]((i * step) % 7 + 1))
    return out^


def _check[d: DType, r: Int, c: Int, k: Int]() raises:
    """Checks `r x c` operands, and a product with a `c x k` one."""
    comptime S = Scalar[d]
    var a = la.smatrix[r, c, S](flat_list=_numbers[d](r * c, 5))
    var b = la.smatrix[r, c, S](flat_list=_numbers[d](r * c, 3))
    var e = la.smatrix[c, k, S](flat_list=_numbers[d](c * k, 4))
    var ma = la.Matrix[S](_numbers[d](r * c, 5), r, c)
    var mb = la.Matrix[S](_numbers[d](r * c, 3), r, c)
    var me = la.Matrix[S](_numbers[d](c * k, 4), c, k)
    var w = String(d, " ", r, "x", c, "x", k, ": ")
    _same[d](rebind_var[la.Matrix[S]]((a + b).to_matrix()), ma + mb, w + "+")
    _same[d](rebind_var[la.Matrix[S]]((a - b).to_matrix()), ma - mb, w + "-")
    _same[d](
        rebind_var[la.Matrix[S]]((a.mul(b)).to_matrix()), ma.mul(mb), w + "mul"
    )
    comptime if d.is_floating_point():
        _same[d](
            rebind_var[la.Matrix[S]]((a.div(b)).to_matrix()),
            ma.div(mb),
            w + "div",
        )
    _same[d](rebind_var[la.Matrix[S]]((a @ e).to_matrix()), ma @ me, w + "@")
    _same[d](rebind_var[la.Matrix[S]]((a * e).to_matrix()), ma @ me, w + "*")


def _check_shapes[d: DType]() raises:
    _check[d, 1, 1, 1]()
    _check[d, 2, 2, 2]()
    _check[d, 3, 3, 3]()
    _check[d, 2, 3, 4]()
    _check[d, 3, 2, 5]()
    _check[d, 1, 5, 1]()
    _check[d, 5, 1, 3]()
    _check[d, 4, 7, 2]()


def test_integers() raises:
    _check_shapes[DType.int8]()
    _check_shapes[DType.int32]()
    _check_shapes[DType.int64]()
    _check_shapes[DType.uint8]()
    _check_shapes[DType.uint64]()


def test_floating_point() raises:
    _check_shapes[DType.float16]()
    _check_shapes[DType.float32]()
    _check_shapes[DType.float64]()


def main() raises:
    testing.TestSuite.discover_tests[__functions_in_module()]().run()
