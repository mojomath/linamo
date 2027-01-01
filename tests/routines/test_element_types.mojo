"""Every element-wise routine, reduction and search over every scalar type.

The other files use `Float64` almost alone. Here each routine is compared with
a plain loop, on operands stored by row, by column, with steps and in reverse.
Nine columns leave a tail behind every vector width that fits a row.
"""
import std.testing as testing
import linamo as la

comptime ROWS = 5
comptime COLS = 9


def _value[d: DType](i: Int, j: Int) -> Scalar[d]:
    """Small numbers, negative ones and zeros among them if the type has any."""
    var k = (i * 7 + j * 5 + i * j) % 11
    comptime if d == DType.bool:
        return la.bool_(k % 2 == 0).cast[d]()
    elif d.is_unsigned():
        return Scalar[d](k)
    else:
        return Scalar[d](k - 4)


def _divisor[d: DType](i: Int, j: Int) -> Scalar[d]:
    """Never zero, and of both signs if the type has them."""
    var k = (i * 3 + j * 5 + i * j) % 4 + 1
    comptime if d == DType.bool:
        return la.bool_(k % 2 == 0).cast[d]()
    elif d.is_unsigned():
        return Scalar[d](k)
    else:
        return Scalar[d](-k if (i + j) % 3 == 0 else k)


def _parent[
    d: DType
](f: def(Int, Int) thin -> Scalar[d], layout: Int) raises -> la.Matrix[
    Scalar[d]
]:
    """A matrix whose view `_see(_, layout)` holds `f(i, j)` at `[i, j]`."""
    var nrows = 2 * ROWS + 1 if layout == 2 else ROWS
    var ncols = 3 * COLS + 1 if layout == 2 else COLS
    var m = la.matrix[Scalar[d]](
        flat_list=List[Scalar[d]](length=nrows * ncols, fill=1),
        nrows=nrows,
        ncols=ncols,
        order="F" if layout == 1 else "C",
    )
    for i in range(ROWS):
        for j in range(COLS):
            if layout == 2:
                m[2 * i + 1, 3 * j + 1] = f(i, j)
            elif layout == 3:
                m[ROWS - 1 - i, COLS - 1 - j] = f(i, j)
            else:
                m[i, j] = f(i, j)
    return m^


def _see[
    d: DType, o: ImmOrigin
](m: la.MatrixView[Scalar[d], o], layout: Int) raises -> la.MatrixView[
    Scalar[d], o
]:
    if layout == 2:
        return m[1::2, 1::3]
    if layout == 3:
        return m[::-1, ::-1]
    return m


def _same[
    d: DType
](
    got: la.Matrix[Scalar[d]],
    func: def(Int, Int) thin -> Scalar[d],
    what: String,
) raises:
    """Checks that `got[i, j]` is `func(i, j)` everywhere."""
    testing.assert_equal(got.nrows(), ROWS, msg=what)
    testing.assert_equal(got.ncols(), COLS, msg=what)
    for i in range(ROWS):
        for j in range(COLS):
            testing.assert_equal(got[i, j], func(i, j), msg=what)


def _check_comparisons[d: DType](layout: Int, other: Int) raises:
    var pa = _parent[d](_value[d], layout)
    var pb = _parent[d](_divisor[d], other)
    var a = _see(pa.view(), layout)
    var b = _see(pb.view(), other)
    var s = _value[d](1, 2)
    var w = String(d, " layouts ", layout, " and ", other, ": ")

    def lt(i: Int, j: Int) -> la.bool_:
        return _value[d](i, j).lt(_divisor[d](i, j))

    def le(i: Int, j: Int) -> la.bool_:
        return _value[d](i, j).le(_divisor[d](i, j))

    def gt(i: Int, j: Int) -> la.bool_:
        return _value[d](i, j).gt(_divisor[d](i, j))

    def ge(i: Int, j: Int) -> la.bool_:
        return _value[d](i, j).ge(_divisor[d](i, j))

    def eq(i: Int, j: Int) -> la.bool_:
        return _value[d](i, j).eq(_divisor[d](i, j))

    def ne(i: Int, j: Int) -> la.bool_:
        return _value[d](i, j).ne(_divisor[d](i, j))

    _same(a < b, lt, w + "<")
    _same(a <= b, le, w + "<=")
    _same(a > b, gt, w + ">")
    _same(a >= b, ge, w + ">=")
    _same(a == b, eq, w + "==")
    _same(a != b, ne, w + "!=")

    def lts(i: Int, j: Int) -> la.bool_:
        return _value[d](i, j).lt(_value[d](1, 2))

    def ges(i: Int, j: Int) -> la.bool_:
        return _value[d](i, j).ge(_value[d](1, 2))

    def eqs(i: Int, j: Int) -> la.bool_:
        return _value[d](i, j).eq(_value[d](1, 2))

    _same(a < s, lts, w + "< scalar")
    _same(a >= s, ges, w + ">= scalar")
    _same(a == s, eqs, w + "== scalar")

    def both(i: Int, j: Int) -> la.bool_:
        return (_value[d](i, j) != 0) & (_divisor[d](i, j) != 0)

    def either(i: Int, j: Int) -> la.bool_:
        return (_value[d](i, j) != 0) | (_divisor[d](i, j) != 0)

    def one(i: Int, j: Int) -> la.bool_:
        return (_value[d](i, j) != 0) ^ (_divisor[d](i, j) != 0)

    def none(i: Int, j: Int) -> la.bool_:
        return _value[d](i, j).eq(0)

    _same(la.logical_and(a, b), both, w + "logical_and")
    _same(la.logical_or(a, b), either, w + "logical_or")
    _same(la.logical_xor(a, b), one, w + "logical_xor")
    _same(la.logical_not(a), none, w + "logical_not")


def _check_arithmetic[d: DType](layout: Int, other: Int) raises:
    var pa = _parent[d](_value[d], layout)
    var pb = _parent[d](_divisor[d], other)
    var a = _see(pa.view(), layout)
    var b = _see(pb.view(), other)
    var s = _divisor[d](0, 0)
    var w = String(d, " layouts ", layout, " and ", other, ": ")

    def add(i: Int, j: Int) -> Scalar[d]:
        return _value[d](i, j) + _divisor[d](i, j)

    def sub(i: Int, j: Int) -> Scalar[d]:
        return _value[d](i, j) - _divisor[d](i, j)

    def mul(i: Int, j: Int) -> Scalar[d]:
        return _value[d](i, j) * _divisor[d](i, j)

    def div(i: Int, j: Int) -> Scalar[d]:
        return _value[d](i, j) / _divisor[d](i, j)

    def floordiv(i: Int, j: Int) -> Scalar[d]:
        return _value[d](i, j) // _divisor[d](i, j)

    def mod(i: Int, j: Int) -> Scalar[d]:
        return _value[d](i, j) % _divisor[d](i, j)

    _same(a + b, add, w + "+")
    _same(a - b, sub, w + "-")
    _same(a.mul(b), mul, w + "mul")
    comptime if d.is_floating_point():
        _same(a.div(b), div, w + "div")
    _same(a // b, floordiv, w + "//")
    _same(a % b, mod, w + "%")

    def divs(i: Int, j: Int) -> Scalar[d]:
        return _value[d](i, j) / _divisor[d](0, 0)

    def floors(i: Int, j: Int) -> Scalar[d]:
        return _value[d](i, j) // _divisor[d](0, 0)

    def mods(i: Int, j: Int) -> Scalar[d]:
        return _value[d](i, j) % _divisor[d](0, 0)

    def rsub(i: Int, j: Int) -> Scalar[d]:
        return _divisor[d](0, 0) - _value[d](i, j)

    def rdiv(i: Int, j: Int) -> Scalar[d]:
        return _divisor[d](0, 0) / _divisor[d](i, j)

    def cube(i: Int, j: Int) -> Scalar[d]:
        return _value[d](i, j) * _value[d](i, j) * _value[d](i, j)

    comptime if d.is_floating_point():
        _same(a / s, divs, w + "/ scalar")
    _same(a // s, floors, w + "// scalar")
    _same(a % s, mods, w + "% scalar")
    _same(s - a, rsub, w + "scalar -")
    comptime if d.is_floating_point():
        _same(s / b, rdiv, w + "scalar /")
    _same(a.pow(3), cube, w + "pow")

    var t = la.contiguous(a, order="F" if layout == 1 else "C")
    t += b
    _same(t, add, w + "+=")
    t.set(a)
    t //= b
    _same(t, floordiv, w + "//=")
    t.set(a)
    t %= b
    _same(t, mod, w + "%=")
    t.set(a)
    t //= s
    _same(t, floors, w + "//= scalar")
    t.set(a)
    t %= s
    _same(t, mods, w + "%= scalar")


def _check_lanes[d: DType](layout: Int) raises:
    """Reductions, running sums, searches and sorts along both axes."""
    var pa = _parent[d](_value[d], layout)
    var a = _see(pa.view(), layout)
    var w = String(d, " layout ", layout, ": ")
    for axis in range(2):
        var lanes = COLS if axis == 0 else ROWS
        var length = ROWS if axis == 0 else COLS
        var low = la.min(a, axis)
        var high = la.max(a, axis)
        var first_low = la.argmin(a, axis)
        var first_high = la.argmax(a, axis)
        var every = la.all(a, axis)
        var some = la.any(a, axis)
        var order = la.argsort(a, axis)
        var sorted = la.sort(a, axis)
        testing.assert_equal(low.size(), lanes)
        testing.assert_equal(order.nrows(), ROWS)
        for k in range(lanes):
            var lane = List[Scalar[d]]()
            for i in range(length):
                lane.append(a[i, k] if axis == 0 else a[k, i])
            var at_low = 0
            var at_high = 0
            var zeros = 0
            for i in range(length):
                if lane[i].lt(lane[at_low]):
                    at_low = i
                if lane[i].gt(lane[at_high]):
                    at_high = i
                zeros += 1 if lane[i].eq(0) else 0
            var r = 0 if axis == 0 else k
            var c = k if axis == 0 else 0
            testing.assert_equal(low[r, c], lane[at_low], msg=w + "min")
            testing.assert_equal(high[r, c], lane[at_high], msg=w + "max")
            testing.assert_equal(Int(first_low[r, c]), at_low, msg=w + "argmin")
            testing.assert_equal(
                Int(first_high[r, c]), at_high, msg=w + "argmax"
            )
            testing.assert_equal(Bool(every[r, c]), zeros == 0, msg=w + "all")
            testing.assert_equal(
                Bool(some[r, c]), zeros < length, msg=w + "any"
            )
            var before = -1
            for i in range(length):
                var p = Int(order[i, k] if axis == 0 else order[k, i])
                var x = sorted[i, k] if axis == 0 else sorted[k, i]
                testing.assert_equal(x, lane[p], msg=w + "sort and argsort")
                if i > 0:
                    testing.assert_true(
                        lane[before].lt(lane[p])
                        or (lane[before].eq(lane[p]) and before < p),
                        msg=w + "argsort is ascending and stable",
                    )
                before = p


def _check_running[d: DType](layout: Int) raises:
    """Products and running sums, which a mask does not have."""
    var pa = _parent[d](_divisor[d], layout)
    var a = _see(pa.view(), layout)
    var w = String(d, " layout ", layout, ": ")
    for axis in range(2):
        var products = la.prod(a, axis)
        var sums = la.sum(a, axis)
        var run_sum = la.cumsum(a, axis)
        var run_prod = la.cumprod(a, axis)
        for k in range(COLS if axis == 0 else ROWS):
            var total = Scalar[d](0)
            var product = Scalar[d](1)
            for i in range(ROWS if axis == 0 else COLS):
                var r = i if axis == 0 else k
                var c = k if axis == 0 else i
                total += a[r, c]
                product *= a[r, c]
                testing.assert_equal(run_sum[r, c], total, msg=w + "cumsum")
                testing.assert_equal(run_prod[r, c], product, msg=w + "cumprod")
            var r = 0 if axis == 0 else k
            var c = k if axis == 0 else 0
            testing.assert_equal(sums[r, c], total, msg=w + "sum")
            testing.assert_equal(products[r, c], product, msg=w + "prod")


def _check[d: DType]() raises:
    for layout in range(4):
        for other in range(4):
            _check_comparisons[d](layout, other)
            comptime if d != DType.bool:
                _check_arithmetic[d](layout, other)
        _check_lanes[d](layout)
        comptime if d != DType.bool:
            _check_running[d](layout)


def test_signed_integers() raises:
    """Floor division and modulo of negative numbers, above all."""
    _check[DType.int8]()
    _check[DType.int32]()
    _check[DType.int64]()


def test_unsigned_integers() raises:
    """A difference wraps around, as the plain one does."""
    _check[DType.uint8]()
    _check[DType.uint32]()
    _check[DType.uint64]()


def test_floating_point() raises:
    _check[DType.float16]()
    _check[DType.float32]()
    _check[DType.float64]()


def test_masks() raises:
    _check[DType.bool]()


def main() raises:
    testing.TestSuite.discover_tests[__functions_in_module()]().run()
