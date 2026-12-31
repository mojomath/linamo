"""Every routine gives the same answer for a view as for its dense copy.

Each case is one embedding of the same logical matrix: dense C, dense F, a
block inside a larger matrix, every second row and column, reversed, and
whole rows of a taller matrix (dense, but with an offset). The
cells around the block hold a wrong value on purpose, so an ignored offset or
stride shows.
"""
import std.testing as testing
import linamo as la
from linamo.routines.math import _matmul_view_simd
from linamo.routines.mutation import view_mut, rows_mut, fill, assign, store


def embed[d: DType](k: Int, nr: Int, nc: Int) raises -> la.Matrix[Scalar[d]]:
    """A parent for layout `k` whose view `see(k, ...)` is the same matrix."""
    var br = nr
    var bc = nc
    var r0 = 0
    var c0 = 0
    var rs = 1
    var cs = 1
    if k == 2:
        br = nr + 3
        bc = nc + 4
        r0 = 2
        c0 = 3
    elif k == 3:
        br = 2 * nr + 1
        bc = 2 * nc + 1
        r0 = 1
        c0 = 1
        rs = 2
        cs = 2
    elif k == 5:
        br = nr + 3
        r0 = 2
    elif k == 4:
        r0 = nr - 1
        c0 = nc - 1
        rs = -1
        cs = -1
    var p = la.matrix[Scalar[d]](
        flat_list=List[Scalar[d]](length=br * bc, fill=77),
        nrows=br,
        ncols=bc,
        order="F" if k == 1 else "C",
    )
    for i in range(nr):
        for j in range(nc):
            p[r0 + i * rs, c0 + j * cs] = Scalar[d](
                (i * 7 + j * 5 + i * j) % 11 + 1
            )
    return p^


def see[
    d: DType, o: ImmOrigin
](
    p: la.MatrixView[Scalar[d], o], k: Int, nr: Int, nc: Int
) raises -> la.MatrixView[Scalar[d], o]:
    if k == 2:
        return p[Slice(2, 2 + nr), Slice(3, 3 + nc)]
    elif k == 3:
        return p[Slice(1, 2 * nr + 1, 2), Slice(1, 2 * nc + 1, 2)]
    elif k == 5:
        return p[Slice(2, 2 + nr), :]
    elif k == 4:
        return p[::-1, ::-1]
    return p


def same[
    d: DType
](a: la.Matrix[Scalar[d]], b: la.Matrix[Scalar[d]], what: String) raises:
    testing.assert_equal(a.nrows(), b.nrows(), msg=what)
    testing.assert_equal(a.ncols(), b.ncols(), msg=what)
    for i in range(a.nrows()):
        for j in range(a.ncols()):
            var x = Float64(a[i, j])
            var y = Float64(b[i, j])
            testing.assert_true(
                x == y or abs(x - y) <= 1e-5 * abs(y),
                msg=what
                + " at "
                + String(i)
                + ","
                + String(j)
                + ": "
                + String(x)
                + " vs "
                + String(y),
            )


def check[d: DType](nr: Int, nc: Int) raises:
    for k in range(6):
        var pa = embed[d](k, nr, nc)
        var v = see(pa.view().as_imm(), k, nr, nc)
        var a = v.to_matrix()
        for k2 in range(6):
            var w0 = (
                String(d)
                + " "
                + String(nr)
                + "x"
                + String(nc)
                + " layouts "
                + String(k)
                + ","
                + String(k2)
                + ": "
            )
            var pb = embed[d](k2, nr, nc)
            var w = see(pb.view().as_imm(), k2, nr, nc)
            var b = w.to_matrix()
            same(v + w, a + b, w0 + "add")
            same(v - w, a - b, w0 + "sub")
            same(la.mul(v, w), la.mul(a, b), w0 + "mul")
            testing.assert_true(la.all(v == w), msg=w0 + "equal")
            comptime if d.is_floating_point():
                testing.assert_true(la.allclose(v, w), msg=w0 + "allclose")
            var pc = embed[d](k2, nc, nr)
            var c = see(pc.view().as_imm(), k2, nc, nr)
            var want = la.zeros[Scalar[d]](nr, nr)
            for i in range(nr):
                for j in range(nr):
                    for q in range(nc):
                        want[i, j] += a[i, q] * c[q, j]
            same(v @ c, want, w0 + "@")
            same(_matmul_view_simd[use_blas=False](v, c), want, w0 + "matmul")
            var t = a.copy()
            t += w
            same(t, a + b, w0 + "+=")
        var w1 = String(d) + " layout " + String(k) + ": "
        same(v + Scalar[d](3), a + Scalar[d](3), w1 + "scalar add")
        comptime if d.is_floating_point():
            var close = la.scalar_isclose(v, a[0, 0])
            for i in range(nr):
                for j in range(nc):
                    testing.assert_equal(
                        Bool(close[i, j]),
                        a[i, j] == a[0, 0],
                        msg=w1 + "scalar_isclose",
                    )
        same(la.reshape(v, nc, nr), la.reshape(a, nc, nr), w1 + "reshape")
        same(
            la.reshape_view(la.contiguous(v), nc, nr).to_matrix(),
            la.reshape(a, nc, nr),
            w1 + "reshape_view",
        )
        same(
            la.broadcast_to(v[0:1, :], 3, nc).to_matrix()[1:2, :].to_matrix(),
            a[0:1, :].to_matrix(),
            w1 + "broadcast_to",
        )
        same(v.as_imm().to_matrix(), a, w1 + "as_imm")
        same(la.contiguous(v), a, w1 + "contiguous")
        same(la.contiguous(v, order="F"), a, w1 + "contiguous F")
        same(la.transpose(v), la.transpose(a), w1 + "transpose")
        for ax in range(2):
            same(la.sum(v, ax), la.sum(a, ax), w1 + "sum")
            same(la.max(v, ax), la.max(a, ax), w1 + "max")
            same(la.sort(v, ax), la.sort(a, ax), w1 + "sort")
            same(la.cumsum(v, ax), la.cumsum(a, ax), w1 + "cumsum")
            same(la.cumprod(v, ax), la.cumprod(a, ax), w1 + "cumprod")
        testing.assert_equal(la.argmax(v), la.argmax(a), msg=w1 + "argmax")
        for j in range(nc):
            testing.assert_equal(
                v.load[1](nr - 1, j), a[nr - 1, j], msg=w1 + "load"
            )
        if nc >= 4:
            testing.assert_equal(
                v.load[4](nr - 1, nc - 4),
                a.load[4](nr - 1, nc - 4),
                msg=w1 + "load 4",
            )
        var i = 0
        for row in v.rows():
            same(
                row.to_matrix(), a[Slice(i, i + 1), :].to_matrix(), w1 + "rows"
            )
            i += 1
        var j = 0
        for col in v.cols():
            same(
                col.to_matrix(), a[:, Slice(j, j + 1)].to_matrix(), w1 + "cols"
            )
            j += 1


def test_views_of_whole_rows_and_fortran_order() raises:
    var m = la.reshape(la.arange[Float64](0, 24), 6, 4)
    var tail = m[2:6, :]
    same(
        la.reshape_view(tail, 2, 8).to_matrix(),
        la.reshape(tail.to_matrix(), 2, 8),
        "reshape_view with an offset",
    )
    var f = la.contiguous(m, order="F")
    var i = 0
    for row in rows_mut(f):
        same(row.to_matrix(), m[Slice(i, i + 1), :].to_matrix(), "rows_mut")
        i += 1
    var np = la.to_numpy(f)
    same(la.from_numpy(np), m, "to_numpy")


def test_float64() raises:
    for s in [(1, 1), (1, 9), (9, 1), (3, 4), (17, 5)]:
        check[DType.float64](s[0], s[1])


def test_float32() raises:
    for s in [(1, 9), (3, 4), (17, 5)]:
        check[DType.float32](s[0], s[1])


def test_int64() raises:
    for s in [(1, 9), (3, 4), (17, 5)]:
        check[DType.int64](s[0], s[1])


def main() raises:
    testing.TestSuite.discover_tests[__functions_in_module()]().run()
