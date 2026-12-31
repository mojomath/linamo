"""
Numpy-powered integration tests for matrix arithmetic operations.

Uses numpy.random to generate arbitrary-sized matrices and compares
linamo results against numpy as ground truth.
"""

import std.testing as testing
from linamo.routines.math import add, sub, mul, div, matmul
from linamo.routines.math import _matmul_view_simd
from linamo.routines.math import _matmul_accelerate, _uses_accelerate
from linamo.routines.math import add, sub, mul, div
from linamo.routines.manipulation import broadcast_to, contiguous
from linamo.types.matrix import Matrix
from linamo.types.matrix_view import MatrixView
from linamo.routines.numpy_interop import from_numpy, to_numpy
from linamo.utils.test_utils import assert_matrices_close
from std.python import Python, PythonObject


# ===----------------------------------------------------------------------===#
# Helpers
# ===----------------------------------------------------------------------===#


def _test_elementwise_op(
    np: PythonObject,
    r: Int,
    c: Int,
    op_name: String,
) raises:
    """Helper: test a+b, a-b, a*b, a/b against numpy for shape (r, c)."""
    np.random.seed(7)
    var a_np = np.random.rand(r, c)
    var b_np = np.random.rand(r, c) + 0.1  # avoid near-zero for div
    var a = from_numpy(a_np)
    var b = from_numpy(b_np)
    var label = op_name + " " + String(r) + "x" + String(c)
    if op_name == "add":
        assert_matrices_close(
            add(a, b),
            from_numpy(np.add(a_np, b_np)),
            msg=label,
            atol=1e-12,
        )
    elif op_name == "sub":
        assert_matrices_close(
            sub(a, b),
            from_numpy(np.subtract(a_np, b_np)),
            msg=label,
            atol=1e-12,
        )
    elif op_name == "mul":
        assert_matrices_close(
            mul(a, b),
            from_numpy(np.multiply(a_np, b_np)),
            msg=label,
            atol=1e-12,
        )
    elif op_name == "div":
        assert_matrices_close(
            div(a, b),
            from_numpy(np.divide(a_np, b_np)),
            msg=label,
            atol=1e-10,
        )


def _test_matmul(np: PythonObject, m: Int, k: Int, n: Int) raises:
    """Helper: test matmul (m,k) @ (k,n) against numpy."""
    np.random.seed(7)
    var a_np = np.random.rand(m, k)
    var b_np = np.random.rand(k, n)
    var a = from_numpy(a_np)
    var b = from_numpy(b_np)
    var expected = from_numpy(np.matmul(a_np, b_np))
    assert_matrices_close(
        matmul(a, b),
        expected,
        msg="matmul "
        + String(m)
        + "x"
        + String(k)
        + " @ "
        + String(k)
        + "x"
        + String(n),
        atol=1e-9,
    )


# ===----------------------------------------------------------------------===#
# Elementwise ops vs numpy
# ===----------------------------------------------------------------------===#


def test_add_random() raises:
    """Tests add(A, B) == np.add(A, B) with random matrices of various sizes."""
    var np = Python.import_module("numpy")
    _test_elementwise_op(np, 3, 4, "add")
    _test_elementwise_op(np, 1, 1, "add")
    _test_elementwise_op(np, 7, 13, "add")
    _test_elementwise_op(np, 16, 16, "add")
    _test_elementwise_op(np, 1, 50, "add")
    _test_elementwise_op(np, 50, 1, "add")


def test_sub_random() raises:
    """Tests sub(A, B) == np.subtract(A, B) with random matrices."""
    var np = Python.import_module("numpy")
    _test_elementwise_op(np, 4, 5, "sub")
    _test_elementwise_op(np, 1, 1, "sub")
    _test_elementwise_op(np, 10, 3, "sub")
    _test_elementwise_op(np, 8, 8, "sub")


def test_mul_random() raises:
    """Tests mul(A, B) == np.multiply(A, B) (Hadamard) with random matrices."""
    var np = Python.import_module("numpy")
    _test_elementwise_op(np, 5, 6, "mul")
    _test_elementwise_op(np, 1, 1, "mul")
    _test_elementwise_op(np, 12, 9, "mul")
    _test_elementwise_op(np, 20, 20, "mul")


def test_div_random() raises:
    """Tests div(A, B) == np.divide(A, B) with random positive matrices."""
    var np = Python.import_module("numpy")
    _test_elementwise_op(np, 3, 3, "div")
    _test_elementwise_op(np, 1, 1, "div")
    _test_elementwise_op(np, 6, 10, "div")
    _test_elementwise_op(np, 15, 15, "div")


# ===----------------------------------------------------------------------===#
# Matmul vs numpy
# ===----------------------------------------------------------------------===#


def test_matmul_square_random() raises:
    """Tests matmul(A, B) == np.matmul(A, B) for random square matrices."""
    var np = Python.import_module("numpy")
    _test_matmul(np, 1, 1, 1)
    _test_matmul(np, 2, 2, 2)
    _test_matmul(np, 4, 4, 4)
    _test_matmul(np, 7, 7, 7)
    _test_matmul(np, 16, 16, 16)
    _test_matmul(np, 32, 32, 32)


def test_matmul_rect_random() raises:
    """Tests matmul(A, B) == np.matmul(A, B) for random rectangular matrices."""
    var np = Python.import_module("numpy")
    _test_matmul(np, 2, 5, 3)
    _test_matmul(np, 1, 10, 1)
    _test_matmul(np, 8, 4, 12)
    _test_matmul(np, 13, 7, 9)
    _test_matmul(np, 3, 1, 5)


def test_matmul_large_random() raises:
    """Tests matmul for larger matrices (64x48 @ 48x64)."""
    var np = Python.import_module("numpy")
    _test_matmul(np, 64, 48, 64)


# ===----------------------------------------------------------------------===#
# Matmul over every pair of layouts
# ===----------------------------------------------------------------------===#
# `matmul` picks one of four kernels from the operands' layouts, and the tests
# above only ever take the first (both C-order). Here each operand comes in
# C-order, F-order, as a block of a larger C- or F-order matrix (padded rows or
# columns and a nonzero offset) and as a strided view. The pairs reach every
# kernel: B row-contiguous (any A with a C-order B), C-order A with F-order B,
# A column-contiguous (an F-order A, or an `n x 1` one) and the general
# fallback. Each product is taken twice, because a kernel that reuses a stale
# buffer can pass once and fail the next time (issue #1).
#
# On macOS, float32 and float64 products of at least 512 scalar multiplications
# go to Accelerate, in place where it can read the operand and after a copy
# where it cannot. Each product is therefore also taken with `use_blas=False`,
# so that Linamo's own kernels stay covered there.


def _check_matmul[
    dtype: DType, oa: Origin, ob: Origin, //
](
    a: MatrixView[Scalar[dtype], oa],
    b: MatrixView[Scalar[dtype], ob],
    want: Matrix[Scalar[dtype]],
    label: String,
    atol: Float64,
) raises:
    for t in range(2):
        var call = ", call " + String(t)
        assert_matrices_close(matmul(a, b), want, msg=label + call, atol=atol)
        assert_matrices_close(
            _matmul_view_simd[use_blas=False](a, b),
            want,
            msg=label + " (own kernel)" + call,
            atol=atol,
        )


def _interleave_zeros(np: PythonObject, x: PythonObject) raises -> PythonObject:
    """Returns `x` with a zero column after each of its columns.

    Every second column of the result is `x` again, which is how the tests
    below build a strided view.
    """
    return np.stack(Python.list(x, np.zeros_like(x)), axis=2).reshape(
        x.shape[0], 2 * x.shape[1]
    )


def _pad(np: PythonObject, x: PythonObject) raises -> PythonObject:
    """Returns `x` inside a larger zero matrix, at rows 1.. and columns 2.."""
    return np.pad(x, Python.tuple(Python.tuple(1, 2), Python.tuple(2, 3)))


def _test_matmul_layouts[
    dtype: DType
](np: PythonObject, m: Int, k: Int, n: Int, atol: Float64 = 1e-9) raises:
    """Helper: every layout pair of (m,k) @ (k,n) against numpy."""
    np.random.seed(7)
    var a_np = np.random.rand(m, k)
    var b_np = np.random.rand(k, n)
    var want = from_numpy[Scalar[dtype]](np.matmul(a_np, b_np))

    var a_c = from_numpy[Scalar[dtype]](a_np)
    var a_f = contiguous(a_c, order="F")
    var a_pc = from_numpy[Scalar[dtype]](_pad(np, a_np))
    var a_pf = contiguous(a_pc, order="F")
    var a_big = from_numpy[Scalar[dtype]](_interleave_zeros(np, a_np))

    var b_c = from_numpy[Scalar[dtype]](b_np)
    var b_f = contiguous(b_c, order="F")
    var b_pc = from_numpy[Scalar[dtype]](_pad(np, b_np))
    var b_pf = contiguous(b_pc, order="F")
    var b_big = from_numpy[Scalar[dtype]](_interleave_zeros(np, b_np))

    var b_pc_v = b_pc[1 : k + 1, 2 : n + 2]
    var b_pf_v = b_pf[1 : k + 1, 2 : n + 2]
    var b_s = b_big[0:k, 0 : 2 * n : 2]
    var shape = (
        " " + String(m) + "x" + String(k) + " @ " + String(k) + "x" + String(n)
    )
    var tag = String(dtype) + " "
    _check_matmul_row(
        a_c.view(), b_c, b_f, b_pc_v, b_pf_v, b_s, want, tag + "C", shape, atol
    )
    _check_matmul_row(
        a_f.view(), b_c, b_f, b_pc_v, b_pf_v, b_s, want, tag + "F", shape, atol
    )
    _check_matmul_row(
        a_pc[1 : m + 1, 2 : k + 2],
        b_c,
        b_f,
        b_pc_v,
        b_pf_v,
        b_s,
        want,
        tag + "C block",
        shape,
        atol,
    )
    _check_matmul_row(
        a_pf[1 : m + 1, 2 : k + 2],
        b_c,
        b_f,
        b_pc_v,
        b_pf_v,
        b_s,
        want,
        tag + "F block",
        shape,
        atol,
    )
    _check_matmul_row(
        a_big[0:m, 0 : 2 * k : 2],
        b_c,
        b_f,
        b_pc_v,
        b_pf_v,
        b_s,
        want,
        tag + "strided",
        shape,
        atol,
    )


def _check_matmul_row[
    dtype: DType, oa: Origin, o3: Origin, o4: Origin, o5: Origin, //
](
    a: MatrixView[Scalar[dtype], oa],
    b_c: Matrix[Scalar[dtype]],
    b_f: Matrix[Scalar[dtype]],
    b_pc: MatrixView[Scalar[dtype], o3],
    b_pf: MatrixView[Scalar[dtype], o4],
    b_s: MatrixView[Scalar[dtype], o5],
    want: Matrix[Scalar[dtype]],
    a_name: String,
    shape: String,
    atol: Float64,
) raises:
    """Helper: one layout of A against every layout of B."""
    _check_matmul(a, b_c.view(), want, a_name + " @ C" + shape, atol)
    _check_matmul(a, b_f.view(), want, a_name + " @ F" + shape, atol)
    _check_matmul(a, b_pc, want, a_name + " @ C block" + shape, atol)
    _check_matmul(a, b_pf, want, a_name + " @ F block" + shape, atol)
    _check_matmul(a, b_s, want, a_name + " @ strided" + shape, atol)


def test_matmul_every_layout_pair() raises:
    """Tests matmul for every layout pair against numpy."""
    var np = Python.import_module("numpy")
    _test_matmul_layouts[DType.float64](np, 2, 2, 2)
    _test_matmul_layouts[DType.float64](np, 5, 3, 4)
    # Not a multiple of the SIMD width.
    _test_matmul_layouts[DType.float64](np, 17, 9, 13)
    # A is n x 1, so column-contiguous.
    _test_matmul_layouts[DType.float64](np, 3, 1, 5)
    # Enough columns to run in parallel.
    _test_matmul_layouts[DType.float64](np, 6, 4, 64)
    _test_matmul_layouts[DType.float64](np, 64, 8, 1)
    _test_matmul_layouts[DType.float64](np, 70, 50, 90)
    # One multiplication short of the Accelerate threshold, and thin shapes
    # above it: a dot product and an outer product.
    _test_matmul_layouts[DType.float64](np, 7, 73, 1)
    _test_matmul_layouts[DType.float64](np, 1, 600, 1)
    _test_matmul_layouts[DType.float64](np, 30, 1, 40)


def test_matmul_float32_every_layout_pair() raises:
    """Tests float32 matmul for every layout pair against numpy."""
    var np = Python.import_module("numpy")
    _test_matmul_layouts[DType.float32](np, 5, 3, 4, atol=1e-5)
    _test_matmul_layouts[DType.float32](np, 17, 9, 13, atol=1e-5)
    _test_matmul_layouts[DType.float32](np, 70, 50, 90, atol=1e-4)


def test_matmul_broadcast_operand() raises:
    """Tests matmul with a zero-stride operand, which BLAS cannot read."""
    var np = Python.import_module("numpy")
    np.random.seed(7)
    var a_np = np.random.rand(20, 30)
    var row_np = np.random.rand(1, 40)
    var b_np = np.broadcast_to(row_np, Python.tuple(30, 40))
    var want = from_numpy(np.matmul(a_np, b_np))
    var a = from_numpy(a_np)
    var row = from_numpy(row_np)
    var b = broadcast_to(row, 30, 40)
    _check_matmul(a.view(), b, want, "A @ broadcast", 1e-9)
    var col_np = np.random.rand(20, 1)
    var c_np = np.broadcast_to(col_np, Python.tuple(20, 30))
    var want2 = from_numpy(np.matmul(c_np, b_np))
    var c = broadcast_to(from_numpy(col_np), 20, 30)
    _check_matmul(c, b, want2, "broadcast @ broadcast", 1e-9)


def test_matmul_stepped_and_reversed_views() raises:
    """Tests matmul on views with a row step or a negative step.

    A row-stepped view of a C-order matrix has contiguous rows and a leading
    dimension of twice its width, which BLAS reads in place. A reversed view
    has a negative stride, which BLAS cannot read.
    """
    var np = Python.import_module("numpy")
    np.random.seed(7)
    var a_np = np.random.rand(40, 30)
    var b_np = np.random.rand(60, 50)
    var a = from_numpy(a_np)
    var b = from_numpy(b_np)
    var b_f = contiguous(b, order="F")
    # a[::2, :] is 20 x 30; b[::2, :] is 30 x 50.
    var a_step_np = np.take(a_np, np.arange(0, 40, 2), axis=0)
    var b_step_np = np.take(b_np, np.arange(0, 60, 2), axis=0)
    var want = from_numpy(np.matmul(a_step_np, b_step_np))
    _check_matmul(a[::2, :], b[::2, :], want, "row step @ row step", 1e-9)
    _check_matmul(a[::2, :], b_f[::2, :], want, "row step @ F row step", 1e-9)
    # Reversed rows of A against reversed columns of B.
    var a_rev_np = np.ascontiguousarray(np.flipud(a_np))
    var b_rev_np = np.ascontiguousarray(
        np.fliplr(np.take(b_np, np.arange(30), axis=0))
    )
    var want_rev = from_numpy(np.matmul(a_rev_np, b_rev_np))
    _check_matmul(
        a[::-1, :], b[0:30, ::-1], want_rev, "reversed @ reversed", 1e-9
    )


def test_matmul_operands_sharing_a_buffer() raises:
    """Tests matmul of two views into the same matrix."""
    var np = Python.import_module("numpy")
    np.random.seed(7)
    var m_np = np.random.rand(24, 24)
    var m = from_numpy(m_np)
    var want = from_numpy(np.matmul(m_np, m_np))
    _check_matmul(m.view(), m.view(), want, "M @ M", 1e-9)
    # Overlapping blocks of the one buffer.
    var want_b = from_numpy(
        np.matmul(
            np.take(
                np.take(m_np, np.arange(0, 16), axis=0),
                np.arange(0, 16),
                axis=1,
            ),
            np.take(
                np.take(m_np, np.arange(4, 20), axis=0),
                np.arange(4, 20),
                axis=1,
            ),
        )
    )
    _check_matmul(m[0:16, 0:16], m[4:20, 4:20], want_b, "overlapping", 1e-9)


def test_matmul_accelerate_is_taken() raises:
    """Tests that the Accelerate call itself succeeds where it is compiled.

    `matmul` falls back to Linamo's kernels without a word if the library or
    the symbol cannot be loaded, so the tests above would pass either way.
    """
    comptime if _uses_accelerate[DType.float64]():
        var np = Python.import_module("numpy")
        np.random.seed(7)
        var a_np = np.random.rand(16, 16)
        var b_np = np.random.rand(16, 16)
        var a = from_numpy(a_np)
        var b = from_numpy(b_np)
        var want = from_numpy(np.matmul(a_np, b_np))
        var got = Matrix[Float64](16, 16, 16, 1)
        testing.assert_true(
            _matmul_accelerate(a.view(), b.view(), got), "dgemm was not called"
        )
        assert_matrices_close(got, want, msg="dgemm", atol=1e-9)
        var a32 = from_numpy[Scalar[DType.float32]](a_np)
        var b32 = from_numpy[Scalar[DType.float32]](b_np)
        var got32 = Matrix[Float32](16, 16, 16, 1)
        testing.assert_true(
            _matmul_accelerate(a32.view(), b32.view(), got32),
            "sgemm was not called",
        )
        assert_matrices_close(
            got32,
            from_numpy[Scalar[DType.float32]](np.matmul(a_np, b_np)),
            msg="sgemm",
            atol=1e-4,
        )


# ===----------------------------------------------------------------------===#
# Scalar ops vs numpy
# ===----------------------------------------------------------------------===#


def test_scalar_add_random() raises:
    """Tests add(A, s) == A + s via numpy."""
    var np = Python.import_module("numpy")
    np.random.seed(7)
    var a_np = np.random.rand(5, 7)
    var s = Float64(py=np.random.rand())
    var a = from_numpy(a_np)
    var expected = from_numpy(a_np + s)
    assert_matrices_close(
        add(a, s),
        expected,
        msg="add",
        atol=1e-12,
    )


def test_scalar_sub_random() raises:
    """Tests sub(A, s) == A - s via numpy."""
    var np = Python.import_module("numpy")
    np.random.seed(7)
    var a_np = np.random.rand(6, 4)
    var s = Float64(py=np.random.rand())
    var a = from_numpy(a_np)
    var expected = from_numpy(a_np - s)
    assert_matrices_close(
        sub(a, s),
        expected,
        msg="sub",
        atol=1e-12,
    )


def test_scalar_mul_random() raises:
    """Tests mul(A, s) == A * s via numpy."""
    var np = Python.import_module("numpy")
    np.random.seed(7)
    var a_np = np.random.rand(8, 3)
    var s = Float64(py=np.random.rand()) * 10.0
    var a = from_numpy(a_np)
    var expected = from_numpy(a_np * s)
    assert_matrices_close(
        mul(a, s),
        expected,
        msg="mul",
        atol=1e-12,
    )


def test_scalar_div_random() raises:
    """Tests div(A, s) == A / s via numpy."""
    var np = Python.import_module("numpy")
    np.random.seed(7)
    var a_np = np.random.rand(4, 9)
    var s = Float64(py=np.random.rand()) + 0.5  # avoid near-zero
    var a = from_numpy(a_np)
    var expected = from_numpy(a_np / s)
    assert_matrices_close(
        div(a, s),
        expected,
        msg="div",
        atol=1e-12,
    )


# ===----------------------------------------------------------------------===#
# Test runner
# ===----------------------------------------------------------------------===#


def main() raises:
    testing.TestSuite.discover_tests[__functions_in_module()]().run()
