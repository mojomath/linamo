"""This module provides indexing and memory layout utilities for Linamo."""


@always_inline
def get_offset(
    row: Int, col: Int, row_stride: Int, col_stride: Int, offset: Int = 0
) -> Int:
    """Returns the position of an element in the buffer.

    Args:
        row: The row index.
        col: The column index.
        row_stride: The step between two rows.
        col_stride: The step between two columns.
        offset: The position of element `[0, 0]`.

    Returns:
        `offset + row * row_stride + col * col_stride`.
    """
    return offset + row * row_stride + col * col_stride


def shape_is_allocatable(nrows: Int, ncols: Int) -> Bool:
    """Checks that the size in bytes of a matrix does not overflow an `Int`.

    `List` does not check it, and would allocate too little memory. The limit
    leaves room for elements of 1024 bytes, more than any number type takes.
    """
    if nrows < 0 or ncols < 0:
        return False
    return ncols == 0 or nrows <= Int.max // 1024 // ncols


def element_count(nrows: Int, ncols: Int) -> Int:
    """Returns `nrows * ncols`, and stops the program if that is no valid size.
    """
    debug_assert[assert_mode="safe"](
        nrows >= 0 and ncols >= 0, "A shape cannot be negative"
    )
    debug_assert[assert_mode="safe"](
        shape_is_allocatable(nrows, ncols), "The shape is too large"
    )
    return nrows * ncols


@always_inline
def indices_within_bounds(row: Int, col: Int, nrows: Int, ncols: Int) -> Bool:
    """Checks if the given row and column indices are within bounds."""
    return (row >= 0) and (row < nrows) and (col >= 0) and (col < ncols)


@always_inline
def layout_fits_buffer(
    nrows: Int, ncols: Int, row_stride: Int, col_stride: Int, length: Int
) -> Bool:
    """Checks that every index of a matrix lands inside a buffer.

    The largest offset any index reaches is the one at `[nrows - 1,
    ncols - 1]`, so bounding that bounds them all. An empty matrix reaches no
    offset at all and always fits.

    Args:
        nrows: The number of rows.
        ncols: The number of columns.
        row_stride: The stride for the row dimension.
        col_stride: The stride for the column dimension.
        length: The number of elements in the buffer.

    Returns:
        True if every index is in range.
    """
    if nrows < 0 or ncols < 0:
        return False
    if nrows == 0 or ncols == 0:
        return True
    return nrows <= length // ncols and view_fits_buffer(
        nrows, ncols, row_stride, col_stride, 0, length
    )


@always_inline
def view_fits_buffer(
    nrows: Int,
    ncols: Int,
    row_stride: Int,
    col_stride: Int,
    offset: Int,
    length: Int,
) -> Bool:
    """Checks that a view, whose strides may be negative, stays in a buffer."""
    if nrows < 0 or ncols < 0:
        return False
    if nrows == 0 or ncols == 0:
        return True
    if offset < 0 or offset >= length:
        return False
    # Bounded before the products below, which could wrap around otherwise.
    if nrows > 1 and row_stride != 0 and nrows - 1 > length // abs(row_stride):
        return False
    if ncols > 1 and col_stride != 0 and ncols - 1 > length // abs(col_stride):
        return False
    var r = (nrows - 1) * row_stride
    var c = (ncols - 1) * col_stride
    var low = offset + min(r, 0) + min(c, 0)
    var high = offset + max(r, 0) + max(c, 0)
    return low >= 0 and high < length


@always_inline
def layout_is_dense(
    nrows: Int, ncols: Int, row_stride: Int, col_stride: Int
) -> Bool:
    """Checks that a stride pair maps distinct indices to distinct offsets.

    Positive strides are necessary but not sufficient: `(1, 1)` on a 2x2 sends
    both `[0, 1]` and `[1, 0]` to offset 1. What rules that out is the stride
    pair being C-major (`row_stride == ncols * col_stride`) or F-major
    (`col_stride == nrows * row_stride`), which are the only two layouts an
    owning matrix is built with. A zero stride fails the positivity test; it is
    a legitimate state for a `MatrixView`, where `broadcast_to` produces one,
    and never for a matrix that owns its buffer.

    Args:
        nrows: The number of rows.
        ncols: The number of columns.
        row_stride: The stride for the row dimension.
        col_stride: The stride for the column dimension.

    Returns:
        True if the layout is C-major or F-major with no padding.
    """
    if nrows == 0 or ncols == 0:
        return True
    if row_stride <= 0 or col_stride <= 0:
        return False
    return row_stride == ncols * col_stride or col_stride == nrows * row_stride
