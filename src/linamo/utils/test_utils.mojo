"""
Test comparison utilities for Linamo.

Provides assertion functions for comparing matrices, including:

- `assert_matrices_equal()`: Exact element-wise comparison.
- `assert_matrices_close()`: Approximate comparison with configurable tolerances.
"""

from std.math import isfinite
from std.testing import assert_true

from linamo.types.matrix_view import MatrixView


def assert_matrices_equal[
    dtype: DType = DType.float64
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
    msg: String = "",
) raises:
    """Assert two matrices have the same shape and exactly equal elements.

    Works with matrices and views of any memory layout.

    Parameters:
        dtype: The data type of the matrix elements.

    Args:
        a: First matrix.
        b: Second matrix.
        msg: Optional message prefix on failure.

    Raises:
        Error: If the shapes or any elements differ.
    """
    assert_matrices_close(a, b, msg, rtol=0, atol=0)


def assert_matrices_close[
    dtype: DType = DType.float64
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
    msg: String = "",
    *,
    rtol: Float64 = 1e-7,
    atol: Float64 = 1e-10,
) raises:
    """Assert two matrices have the same shape and approximately equal elements.

    Uses the formula: |a - b| <= atol + rtol * |b| for each element. An infinity
    matches only itself, and a NaN matches nothing.
    Works with matrices and views of any memory layout.

    Parameters:
        dtype: The data type of the matrix elements.

    Args:
        a: First matrix.
        b: Second matrix.
        msg: Optional message prefix on failure.
        rtol: Relative tolerance (default 1e-7).
        atol: Absolute tolerance (default 1e-10).

    Raises:
        Error: If shapes don't match or any elements exceed tolerance.
    """
    assert_true(
        a.nrows() == b.nrows() and a.ncols() == b.ncols(),
        msg=msg
        + " shape mismatch: ("
        + String(a.nrows())
        + "x"
        + String(a.ncols())
        + ") vs ("
        + String(b.nrows())
        + "x"
        + String(b.ncols())
        + ")",
    )
    for i in range(a.nrows()):
        for j in range(a.ncols()):
            var va = a[i, j]
            var vb = b[i, j]
            if va == vb:
                continue
            # Widened before the subtraction, which could wrap otherwise. With no
            # tolerance the comparison above has decided already.
            var x = Float64(va)
            var y = Float64(vb)
            assert_true(
                (rtol != 0 or atol != 0)
                and isfinite(x)
                and isfinite(y)
                and abs(x - y) <= atol + rtol * abs(y),
                msg=msg
                + " element mismatch at ("
                + String(i)
                + ","
                + String(j)
                + "): "
                + String(va)
                + " vs "
                + String(vb),
            )
