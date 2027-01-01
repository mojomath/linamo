"""
This module defines the `MatrixView` type, which is a view on a `Matrix`.
"""

import std.math as builtin_math

from linamo.errors import IndexError, ValueError
import linamo.routines.linalg
import linamo.routines.math
import linamo.routines.logic
import linamo.routines.manipulation

from decimo import Numeric

from linamo.types.matrix import Matrix
from linamo.types.matrix_iter import MatrixAxisIter
from linamo.utils.element import check_quotient
from linamo.utils.indexing import (
    get_offset,
    indices_within_bounds,
    view_fits_buffer,
)
from linamo.utils.str import element_type_name
from linamo.utils.formatting import (
    ELISION,
    elides,
    gap_position,
    plan_indices,
    trim_fraction,
    write_grid,
    write_header,
)


comptime ReadView[T: Copyable & Deinitable, o: Origin[mut=False]] = MatrixView[
    T, o
]
"""The type of a function argument that is read: a matrix, a view or a writable
view is accepted for `A: ReadView[Float64, _]`."""

comptime WriteView[T: Copyable & Deinitable, o: Origin[mut=True]] = MatrixView[
    T, o
]
"""The type of a function argument that is written to. It accepts what
`view_mut()` returns, as in `var target: WriteView[Float64, _]`."""


def _check_lane(
    index: Int, extent: Int, function: String = "__getitem__()"
) raises:
    """Raises if `index` is not one of the `extent` rows or columns."""
    if index < 0 or index >= extent:
        raise IndexError(
            function=function,
            message=String(
                "Index ",
                index,
                " is out of bounds for an axis of size ",
                extent,
                ". A single index cannot be negative." if index < 0 else ".",
            ),
        )


struct MatrixView[
    mut: Bool, //, Element: Copyable & Deinitable, origin: Origin[mut=mut]
](
    ImplicitlyCopyable,
    Movable,
    Sized,
    Writable where conforms_to(Element, Writable),
):
    """A 2D matrix view type that references another Matrix.

    Parameters:
        mut: Whether the reference to the matrix is mutable.
        Element: The type of the matrix elements.
        origin: The origin of the matrix.
    """

    comptime ElementType = Self.Element
    """The type of the elements in the matrix view. A second name for `Element`."""

    var _data: Span[Self.ElementType, Self.origin]
    """A span representing the data of the matrix view."""
    var _nrows: Int
    """The number of rows in the matrix view."""
    var _ncols: Int
    """The number of columns in the matrix view."""
    var _row_stride: Int
    """The row stride of the matrix view."""
    var _col_stride: Int
    """The column stride of the matrix view."""
    var _offset: Int
    """The offset in the base matrix data where the view starts."""

    # ===--------------------------------------------------------------------===#
    # Retrieve attributes
    # ===--------------------------------------------------------------------===#

    @always_inline
    def data(self) -> Span[Self.ElementType, Self.origin]:
        """Returns the underlying data of the matrix."""
        return self._data

    @always_inline
    def nrows(self) -> Int:
        """Returns the number of rows in the matrix."""
        return self._nrows

    @always_inline
    def ncols(self) -> Int:
        """Returns the number of columns in the matrix."""
        return self._ncols

    @always_inline
    def row_stride(self) -> Int:
        """Returns the row stride of the matrix."""
        return self._row_stride

    @always_inline
    def col_stride(self) -> Int:
        """Returns the column stride of the matrix."""
        return self._col_stride

    @always_inline
    def offset(self) -> Int:
        """Returns the offset in the underlying data buffer for the matrix."""
        return self._offset

    @always_inline
    def size(self) -> Int:
        """Returns the total number of elements in the matrix."""
        return self._nrows * self._ncols

    def is_c_contiguous(self) -> Bool:
        """Returns True if the view is C-contiguous (row-major, dense)."""
        return self._col_stride == 1 and self._row_stride == self._ncols

    def is_f_contiguous(self) -> Bool:
        """Returns True if the view is F-contiguous (column-major, dense)."""
        return self._row_stride == 1 and self._col_stride == self._nrows

    def is_row_contiguous(self) -> Bool:
        """Returns True if elements within each row are contiguous (col_stride == 1).

        Allows padding between rows (row_stride >= ncols).
        """
        return self._col_stride == 1

    def is_col_contiguous(self) -> Bool:
        """Returns True if elements within each column are contiguous (row_stride == 1).

        Allows padding between columns (col_stride >= nrows).
        """
        return self._row_stride == 1

    # ===--------------------------------------------------------------------===#
    # Life Cycle Management
    # ===--------------------------------------------------------------------===#

    def __init__(
        out self,
        buffer: Span[Self.ElementType, Self.origin],
        *,
        nrows: Int,
        ncols: Int,
        row_stride: Int,
        col_stride: Int,
        offset: Int,
    ):
        """Initializes a MatrixView instance that references a Matrix.

        Args:
            buffer: A span representing the matrix data.
            nrows: The number of rows in the view.
            ncols: The number of columns in the view.
            row_stride: The row stride for accessing elements.
            col_stride: The column stride for accessing elements.
            offset: The starting offset in the matrix data.
        """
        debug_assert[assert_mode="safe"](
            view_fits_buffer(
                nrows, ncols, row_stride, col_stride, offset, len(buffer)
            ),
            "`MatrixView` layout overruns its buffer",
        )
        self._data = buffer
        self._nrows = nrows
        self._ncols = ncols
        self._row_stride = row_stride
        self._col_stride = col_stride
        self._offset = offset

    # [Mojo Miji]
    # This is what lets one signature stand in for four. A parameter declared
    # as `MatrixView[T, o]` accepts a `Matrix` too, because the compiler
    # inserts this conversion. It applies to operator dunders as much as to
    # plain routines: `A + B`, `A + V`, `V + B` and `V + V` all resolve to the
    # single view-operand overload.
    #
    # Two details make it work. The argument is `ref m`: only `ref` binds the
    # origin to the caller's storage. Under `imm`, `read` or the default
    # convention, `origin_of(m._data[0])` names the callee's own parameter slot, so
    # the conversion is one no caller can satisfy and every call site fails to
    # compile. And the result is wrapped in `ImmOrigin(...)`, so a `var` matrix
    # yields a *read-only* view; without that, `add(a, a)` would be two mutable
    # borrows of one matrix and would not compile.
    @implicit
    def __init__[
        E: Copyable & Deinitable, //
    ](
        out self: MatrixView[E, ImmOrigin(origin_of(m._data[0]))],
        ref m: Matrix[E],
    ):
        """Converts a `Matrix` into a read-only view of the whole matrix.

        Parameters:
            E: The type of the matrix elements.

        Args:
            m: The matrix to view.
        """
        self._data = Span(m._data).as_imm()
        self._nrows = m.nrows()
        self._ncols = m.ncols()
        self._row_stride = m.row_stride()
        self._col_stride = m.col_stride()
        self._offset = 0

    @implicit
    def __init__[
        E: Copyable & Deinitable, o: Origin, //
    ](out self: MatrixView[E, ImmOrigin(o)], v: MatrixView[E, o]):
        """Converts a writable view into a read-only one, as `as_imm()` does.

        Parameters:
            E: The type of the matrix elements.
            o: The origin of the view.

        Args:
            v: The view to demote.
        """
        self = v.as_imm()

    def __init__(
        out self,
        buffer: Span[Self.ElementType, Self.origin],
        *,
        slice_x: Slice,
        slice_y: Slice,
        initial_nrows: Int,
        initial_ncols: Int,
        initial_row_stride: Int,
        initial_col_stride: Int,
        initial_offset: Int,
    ) raises:
        """Views a region of a layout, selected by two slices.

        Raises:
            ValueError: If the step of a slice is zero.
        """
        if slice_x.step.or_else(1) == 0 or slice_y.step.or_else(1) == 0:
            raise ValueError(
                function="MatrixView", message="The step of a slice is zero."
            )
        debug_assert[assert_mode="safe"](
            view_fits_buffer(
                initial_nrows,
                initial_ncols,
                initial_row_stride,
                initial_col_stride,
                initial_offset,
                len(buffer),
            ),
            "`MatrixView` layout overruns its buffer",
        )
        self._data = buffer
        var start_x, end_x, step_x = slice_x.indices(initial_nrows)
        step_x = max(step_x, -Int.max)  # `ceildiv` cannot negate `Int.min`.
        var start_y, end_y, step_y = slice_y.indices(initial_ncols)
        step_y = max(step_y, -Int.max)
        self._offset = (
            initial_offset
            + start_x * initial_row_stride
            + start_y * initial_col_stride
        )
        # `ceildiv` alone goes negative when the slice selects nothing - the
        # `3:1` and `1:4:-1` forms both give a negative count - and a view with
        # `nrows = -2` reports `len(v) == -2` and silently disagrees with every
        # loop written as `range(start, end, step)`. Python calls these empty,
        # so clamp. Genuine negative steps are untouched: `4:0:-1` is
        # `ceildiv(-4, -1) == 4`.
        self._nrows = max(0, builtin_math.ceildiv(end_x - start_x, step_x))
        self._ncols = max(0, builtin_math.ceildiv(end_y - start_y, step_y))
        self._row_stride = initial_row_stride * step_x
        self._col_stride = initial_col_stride * step_y

    # ===--------------------------------------------------------------------===#
    # Element Access and Mutation
    # ===--------------------------------------------------------------------===#

    @always_inline
    def __getitem__(
        self, row: Int, col: Int
    ) -> ref[Self.origin] Self.ElementType:
        """Accesses an element of the matrix view using row and column indices.
        """
        debug_assert[assert_mode="safe"](
            indices_within_bounds(row, col, self._nrows, self._ncols),
            "`MatrixView` index out of bounds",
        )
        return self._data.unsafe_ptr().unsafe_offset(
            self._offset + row * self._row_stride + col * self._col_stride
        )[]

    # [Mojo Miji]
    # `ImmOrigin(Self.origin)` demotes the origin to a read-only one, so a view
    # of a view is always read-only even when the parent view is mutable. This
    # matches `Matrix.__getitem__` and for the same reason: two mutable views
    # of one matrix cannot both be passed to a single call, which would make
    # `v[0:1, :] - v[1:2, :]` illegal. Use `view_mut(rows, cols)` when you need to
    # write.
    def __getitem__(
        self, rows: Slice, cols: Slice
    ) raises -> MatrixView[Self.Element, ImmOrigin(Self.origin)]:
        """Gets a read-only view of the specified rows and columns."""
        return MatrixView[Self.Element, ImmOrigin(Self.origin)](
            buffer=self._data.as_imm(),
            slice_x=rows,
            slice_y=cols,
            initial_nrows=self._nrows,
            initial_ncols=self._ncols,
            initial_row_stride=self._row_stride,
            initial_col_stride=self._col_stride,
            initial_offset=self._offset,
        )

    # [Mojo Miji]
    # The mirror of `Span.as_imm()`. A mutable view is an exclusive borrow, so
    # it cannot appear twice in one expression; demoting it to a read-only view
    # lifts that restriction, exactly as `&mut T` to `&T` does in Rust. There
    # is no inverse: nothing in the library promotes a read-only view back to a
    # mutable one.
    def as_imm(self) -> MatrixView[Self.Element, ImmOrigin(Self.origin)]:
        """Returns a read-only view over the same elements.

        Returns:
            A view with the same shape, strides and offset, but a read-only
            origin, so that it may be combined with other views of the same
            matrix.
        """
        return MatrixView[Self.Element, ImmOrigin(Self.origin)](
            buffer=self._data.as_imm(),
            nrows=self._nrows,
            ncols=self._ncols,
            row_stride=self._row_stride,
            col_stride=self._col_stride,
            offset=self._offset,
        )

    def __getitem__(
        self, row: Int, cols: Slice
    ) raises -> MatrixView[Self.Element, ImmOrigin(Self.origin)]:
        """Gets a read-only view of one row, as a `1 x n` view."""
        _check_lane(row, self._nrows)
        return self[row : row + 1, cols]

    def __getitem__(
        self, rows: Slice, col: Int
    ) raises -> MatrixView[Self.Element, ImmOrigin(Self.origin)]:
        """Gets a read-only view of one column, as an `n x 1` view."""
        _check_lane(col, self._ncols)
        return self[rows, col : col + 1]

    def unsafe_get(self, row: Int, col: Int) -> Self.ElementType:
        """Gets the element at the specified indices without bounds checking.

        This method is unsafe because it does not perform bounds checking on
        the provided indices. It should only be used when the caller can
        guarantee that the indices are valid.

        Args:
            row: The row index.
            col: The column index.

        Returns:
            The element at the specified indices.
        """
        debug_assert(
            indices_within_bounds(row, col, self._nrows, self._ncols),
            "Debug assertion failed: Indices out of bounds in `unsafe_get`",
        )
        var offset = get_offset(
            row, col, self._row_stride, self._col_stride, self._offset
        )
        return self._data[offset].copy()

    def view(self) -> MatrixView[Self.Element, ImmOrigin(Self.origin)]:
        """Returns a read-only view over the same elements, as `as_imm()` does.
        """
        return self.as_imm()

    # ===--------------------------------------------------------------------===#
    # Writing
    # ===--------------------------------------------------------------------===#
    # [Mojo Miji]
    # `where Self.origin.mut` is checked at the call, so a read-only view has
    # none of these methods. The clause does not refine `Self.origin` inside the
    # body, though: Mojo still checks the body as if the view could be read-only
    # and rejects `self[i, j] = value`. The write therefore goes through a
    # pointer whose origin is cast to a mutable one, which the clause makes
    # sound.

    @always_inline
    def _mut_ptr(
        self,
    ) -> Pointer[
        Self.Element, Self.origin.unsafe_mut_cast[True]()
    ] where Self.origin.mut:
        """Returns the address of element `[0, 0]`, for writing."""
        return (
            self._data.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_offset(self._offset)
        )

    def view_mut(self) -> Self where Self.origin.mut:
        """Returns this view, which is writable already."""
        return self

    def view_mut(
        self, rows: Slice, cols: Slice
    ) raises -> Self where Self.origin.mut:
        """Gets a writable view of a region of this view.

        `v[rows, cols]` is the read-only counterpart.

        Args:
            rows: The rows to include.
            cols: The columns to include.

        Returns:
            A writable view of the region.
        """
        return Self(
            buffer=self._data,
            slice_x=rows,
            slice_y=cols,
            initial_nrows=self._nrows,
            initial_ncols=self._ncols,
            initial_row_stride=self._row_stride,
            initial_col_stride=self._col_stride,
            initial_offset=self._offset,
        )

    def view_mut(
        self, row: Int, cols: Slice
    ) raises -> Self where Self.origin.mut:
        """Gets a writable view of one row."""
        _check_lane(row, self._nrows)
        return self.view_mut(Slice(row, row + 1), cols)

    def view_mut(
        self, rows: Slice, col: Int
    ) raises -> Self where Self.origin.mut:
        """Gets a writable view of one column."""
        _check_lane(col, self._ncols)
        return self.view_mut(rows, Slice(col, col + 1))

    def rows_mut[
        forward: Bool = True
    ](self) -> MatrixAxisIter[
        Self.Element, Self.origin, 0, forward
    ] where Self.origin.mut:
        """Iterates over the rows, yielding each as a writable `1 x ncols` view.

        Parameters:
            forward: True for first-to-last, False for last-to-first.
        """
        return MatrixAxisIter[axis=0, forward=forward](self)

    def cols_mut[
        forward: Bool = True
    ](self) -> MatrixAxisIter[
        Self.Element, Self.origin, 1, forward
    ] where Self.origin.mut:
        """Iterates over the columns, yielding each as a writable `nrows x 1`
        view.

        Parameters:
            forward: True for first-to-last, False for last-to-first.
        """
        return MatrixAxisIter[axis=1, forward=forward](self)

    def set(self, value: Self.ElementType) where Self.origin.mut:
        """Writes one value into every element of the view.

        Args:
            value: The value written to every element.
        """
        var ptr = self._mut_ptr()
        for i in range(self._nrows):
            for j in range(self._ncols):
                ptr.unsafe_offset(
                    get_offset(i, j, self._row_stride, self._col_stride)
                )[] = value.copy()

    def set(
        self, rows: Slice, cols: Slice, value: Self.ElementType
    ) raises where Self.origin.mut:
        """Writes one value into every element of the selected region.

        Args:
            rows: The rows to write to.
            cols: The columns to write to.
            value: The value written to every selected element.
        """
        self.view_mut(rows, cols).set(value)

    def set(
        self, row: Int, cols: Slice, value: Self.ElementType
    ) raises where Self.origin.mut:
        """Writes one value into every selected element of one row."""
        _check_lane(row, self._nrows, "set()")
        self.view_mut(row, cols).set(value)

    def set(
        self, rows: Slice, col: Int, value: Self.ElementType
    ) raises where Self.origin.mut:
        """Writes one value into every selected element of one column."""
        _check_lane(col, self._ncols, "set()")
        self.view_mut(rows, col).set(value)

    def set(
        self, src: MatrixView[Self.Element, _]
    ) raises where Self.origin.mut:
        """Copies `src` into the view.

        Args:
            src: The source, which must match the shape of this view exactly.

        Raises:
            ValueError: If the shapes do not match.
        """
        if self._nrows != src.nrows() or self._ncols != src.ncols():
            raise ValueError(
                function="set()",
                message=String(
                    "Cannot write a ",
                    src.nrows(),
                    "x",
                    src.ncols(),
                    " source into a ",
                    self._nrows,
                    "x",
                    self._ncols,
                    " region.",
                ),
            )
        var ptr = self._mut_ptr()
        for i in range(self._nrows):
            for j in range(self._ncols):
                ptr.unsafe_offset(
                    get_offset(i, j, self._row_stride, self._col_stride)
                )[] = src[i, j].copy()

    def set(
        self, rows: Slice, cols: Slice, src: MatrixView[Self.Element, _]
    ) raises where Self.origin.mut:
        """Copies `src` into the region selected by `rows` and `cols`.

        Args:
            rows: The rows to write to.
            cols: The columns to write to.
            src: The source, which must match the shape of the region exactly.

        Raises:
            ValueError: If the shapes do not match.
        """
        self.view_mut(rows, cols).set(src)

    def set(
        self, row: Int, col: Int, value: Self.ElementType
    ) raises where Self.origin.mut:
        """Writes one element.

        Args:
            row: The row index.
            col: The column index.
            value: The value to write.

        Raises:
            IndexError: If the indices are out of bounds.
        """
        _check_lane(row, self._nrows, "set()")
        _check_lane(col, self._ncols, "set()")
        self._mut_ptr().unsafe_offset(
            get_offset(row, col, self._row_stride, self._col_stride)
        )[] = value.copy()

    def store[
        d: DType, //, width: Int = 1
    ](self, row: Int, col: Int, value: SIMD[d, width]) raises where (
        Self.Element == Scalar[d] and Self.origin.mut
    ):
        """Stores `width` elements along row `row`, starting at column `col`.

        The counterpart of `load`: one vector store when the row is contiguous,
        and one element at a time otherwise.

        Parameters:
            d: The dtype of the elements, deduced from `Self.Element`.
            width: How many elements to store.

        Args:
            row: The row to write to.
            col: The column at which the run starts.
            value: The elements to write.

        Raises:
            IndexError: If the run would leave the view.
        """
        if (
            row < 0
            or row >= self._nrows
            or col < 0
            or col > self._ncols - width
        ):
            raise IndexError(
                function="store()",
                message="SIMD store runs past the last column.",
            )
        var ptr = (
            self._as_simd[d]()
            ._mut_ptr()
            .unsafe_offset(
                get_offset(row, col, self._row_stride, self._col_stride)
            )
        )
        if self._col_stride == 1:
            ptr.unsafe_store(value)
        else:
            for i in range(width):
                ptr.unsafe_offset(i * self._col_stride)[] = value[i]

    # ===--------------------------------------------------------------------===#
    # Length and iteration
    # ===--------------------------------------------------------------------===#

    def __len__(self) -> Int:
        """Returns the number of rows.

        This is the row count rather than the element count so that `len()`
        agrees with what `__iter__` yields, the way it does for any Python
        sequence. Use `size()` for `nrows * ncols`.
        """
        return self._nrows

    def rows[
        forward: Bool = True
    ](self) -> MatrixAxisIter[Self.Element, ImmOrigin(Self.origin), 0, forward]:
        """Iterates over the rows, yielding each as a `1 x ncols` view.

        Nothing is copied. The rows are read-only even if this view is
        writable; use `rows_mut()` to write to them.

        Parameters:
            forward: True for first-to-last, False for last-to-first.
        """
        return MatrixAxisIter[axis=0, forward=forward](self.as_imm())

    def cols[
        forward: Bool = True
    ](self) -> MatrixAxisIter[Self.Element, ImmOrigin(Self.origin), 1, forward]:
        """Iterates over the columns, yielding each as an `nrows x 1` view.

        Parameters:
            forward: True for first-to-last, False for last-to-first.
        """
        return MatrixAxisIter[axis=1, forward=forward](self.as_imm())

    def __iter__(
        self,
    ) -> MatrixAxisIter[Self.Element, ImmOrigin(Self.origin), 0, True]:
        """Iterates over the rows, so `for row in view` walks row views."""
        return self.rows()

    # Mojo 1.0's builtin `reversed()` only accepts specific stdlib containers,
    # so it will not route here. Call `view.__reversed__()` or the clearer
    # `view.rows[False]()` instead; this stays for when a protocol hook lands.
    def __reversed__(
        self,
    ) -> MatrixAxisIter[Self.Element, ImmOrigin(Self.origin), 0, False]:
        """Iterates over the rows from last to first."""
        return self.rows[False]()

    # ===--------------------------------------------------------------------===#
    # SIMD access
    # ===--------------------------------------------------------------------===#

    # [Mojo Miji]
    # `where Self.Element == Scalar[d]` decides whether a method exists, but it does
    # not *refine* `Element` inside the body: the compiler still type-checks the body
    # against the opaque `Element`, so `self` will not bind to a parameter written as
    # `MatrixView[Scalar[d], ...]`. This is the one place that gap is bridged.
    # Every dtype-gated method below routes through it, which is why none of
    # them carries a `rebind` of its own.
    @always_inline
    def _as_simd[
        d: DType
    ](self) -> MatrixView[Scalar[d], Self.origin] where (
        Self.Element == Scalar[d]
    ):
        """Returns `self` with its element type restated as `Scalar[d]`.

        Parameters:
            d: The dtype of the elements, deduced from `Self.Element`.

        Returns:
            The same view, typed so that the SIMD routines accept it.
        """
        return rebind[MatrixView[Scalar[d], Self.origin]](self)

    def load[
        d: DType, //, width: Int = 1
    ](self, row: Int, col: Int) raises -> SIMD[d, width] where (
        Self.Element == Scalar[d]
    ):
        """Loads `width` elements along row `row`, starting at column `col`.

        When the row is contiguous (`col_stride == 1`) this is a single vector
        load. Otherwise - which is what slicing with a step produces - it
        falls back to gathering element by element, so the call is always
        correct and only the speed changes.

        Parameters:
            d: The dtype of the elements, deduced from `Self.Element`.
            width: How many elements to load.

        Args:
            row: The row to read from.
            col: The column at which the run starts.

        Raises:
            IndexError: If the run would leave the view.

        Returns:
            The `width` elements as a SIMD vector.
        """
        if (
            row < 0
            or row >= self._nrows
            or col < 0
            or col > self._ncols - width
        ):
            raise IndexError(
                function="load()",
                message="SIMD load runs past the end of the view.",
            )
        var base = get_offset(
            row, col, self._row_stride, self._col_stride, self._offset
        )
        if self._col_stride == 1:
            return (
                self._as_simd[d]()
                ._data.unsafe_ptr()
                .unsafe_offset(base)
                .unsafe_load[width=width]()
            )
        var result = SIMD[d, width]()
        for i in range(width):
            result[i] = rebind[Scalar[d]](
                self._data[base + i * self._col_stride]
            )
        return result

    # ===--------------------------------------------------------------------===#
    # Materialisation
    # ===--------------------------------------------------------------------===#

    def to_matrix(self) raises Never -> Matrix[Self.Element]:
        """Copies the view into a new owning, C-contiguous `Matrix`.

        This is the one deliberate allocation in the view API. `copy()` returns
        another view of the same data, which is an O(1) handle copy; this walks
        the (possibly strided) view and produces dense owned storage.

        Returns:
            A new `Matrix` holding a dense copy of the viewed elements.
        """
        # The buffer is built by walking the view rather than allocated
        # zero-filled and then overwritten: it is one pass instead of two, and
        # it asks nothing of the element type beyond being copyable, so this
        # works for an element that has no zero.
        var buffer = List[Self.ElementType](capacity=self._nrows * self._ncols)
        for i in range(self._nrows):
            for j in range(self._ncols):
                buffer.append(self[i, j].copy())
        return Matrix[Self.Element](buffer^, self._nrows, self._ncols)

    def transpose(self) raises Never -> Matrix[Self.Element]:
        """Returns the transpose of this view as a new owning matrix.

        The result is C-contiguous regardless of this view's layout.
        Transposing only moves elements, so this exists for every element type.

        Returns:
            A new matrix with the rows and columns exchanged.
        """
        return linamo.routines.linalg.transpose(self)

    def T(self) raises Never -> Matrix[Self.Element]:
        """Returns the transpose of this view; short for `transpose()`.

        The result is a new matrix, not a view. Complex elements are not
        conjugated.

        Returns:
            A new matrix with the rows and columns exchanged.
        """
        return self.transpose()

    def conj_transpose(self) raises Never -> Matrix[Self.Element]:
        """Returns the conjugate transpose of this matrix.

        Element `[i, j]` of the result is the conjugate of element `[j, i]`
        of this matrix.

        Returns:
            A new matrix, transposed and conjugated.
        """
        return linamo.routines.linalg.conj_transpose(self)

    def astype[
        d: DType, target: DType, //, Target: Copyable & Deinitable
    ](self) raises Never -> Matrix[Scalar[target]] where (
        Self.Element == Scalar[d] and Target == Scalar[target]
    ):
        """Returns a C-contiguous copy of this view cast to `target`.

        Like `to_matrix()`, this materialises: the result owns its elements.

        Parameters:
            d: The dtype of this view's elements, deduced from `Self.Element`.
            target: The dtype behind `Target`, deduced rather than
                written.
            Target: The type of the result elements.

        Returns:
            A new `Matrix[Scalar[target]]` with the same shape.
        """
        return linamo.routines.manipulation.astype[Scalar[target]](
            self._as_simd[d]()
        )

    # ===--------------------------------------------------------------------===#
    # String Representation and Writing
    # ===--------------------------------------------------------------------===#

    # [Mojo Miji]
    # Both of these read elements into text, so they exist only when the
    # element type can be written. The struct's `Writable` conformance carries
    # the same condition, which is what keeps `print(view)` available for
    # `MatrixView[Float64]` and absent for a view whose element has no
    # `write_to`.
    def _write_grid[
        W: Writer, //
    ](self, mut writer: W) where conforms_to(Self.Element, Writable):
        """Writes the bracketed grid of elements, without a header.

        A row `plan_indices` leaves out is an empty list, which `write_grid`
        prints as `ELISION`; a column it leaves out carries the mark in every
        row, so it is measured and padded like any other column.
        """
        var elide = elides(self._nrows, self._ncols)
        var rows = plan_indices(self._nrows, elide)
        var cols = plan_indices(self._ncols, elide)
        var cells = List[List[String]]()
        for i in rows:
            var row = List[String]()
            if i >= 0:
                for j in cols:
                    if j >= 0:
                        row.append(
                            trim_fraction(
                                String(
                                    self._data[
                                        self._offset
                                        + i * self._row_stride
                                        + j * self._col_stride
                                    ]
                                )
                            )
                        )
                    else:
                        row.append(String(ELISION))
            cells.append(row^)
        write_grid(writer, cells, gap_position(cols))

    def __str__(self) -> String where conforms_to(Self.Element, Writable):
        """Returns the grid of elements, without the header line."""
        var text = String("")
        self._write_grid(text)
        return text^

    def write_to[
        W: Writer, //
    ](self, mut writer: W) where conforms_to(Self.Element, Writable):
        """Writes the matrix view to a writer, header line first."""
        write_header(
            writer,
            "MatrixView",
            element_type_name[Self.Element](),
            self._nrows,
            self._ncols,
            self._row_stride,
            self._col_stride,
            self._offset,
        )
        writer.write("\n")
        self._write_grid(writer)

    # ===--------------------------------------------------------------------===#
    # Basic math dunders
    # ===--------------------------------------------------------------------===#
    # One overload per operation, taking a view. A `Matrix` right-hand side
    # converts implicitly, so no `Matrix`-operand twin is needed; see the
    # `@implicit` constructor above. The result is always an owning `Matrix`,
    # since an element-wise operation has to allocate somewhere.

    def __add__[
        d: DType, //
    ](self, other: MatrixView[Self.Element, _]) raises -> Matrix[
        Scalar[d]
    ] where (Self.Element == Scalar[d]):
        """Performs element-wise addition."""
        return linamo.routines.math.add(self._as_simd[d](), other._as_simd[d]())

    def __sub__[
        d: DType, //
    ](self, other: MatrixView[Self.Element, _]) raises -> Matrix[
        Scalar[d]
    ] where (Self.Element == Scalar[d]):
        """Performs element-wise subtraction."""
        return linamo.routines.math.sub(self._as_simd[d](), other._as_simd[d]())

    def __mul__[
        d: DType, //
    ](self, other: MatrixView[Self.Element, _]) raises -> Matrix[
        Scalar[d]
    ] where (Self.Element == Scalar[d]):
        """Performs matrix multiplication, the same as `@`."""
        return linamo.routines.math.matmul(
            self._as_simd[d](), other._as_simd[d]()
        )

    def __matmul__[
        d: DType, //
    ](self, other: MatrixView[Self.Element, _]) raises -> Matrix[
        Scalar[d]
    ] where (Self.Element == Scalar[d]):
        """Performs matrix multiplication."""
        return linamo.routines.math.matmul(
            self._as_simd[d](), other._as_simd[d]()
        )

    def __neg__[
        d: DType, //
    ](self) raises Never -> Matrix[Scalar[d]] where Self.Element == Scalar[d]:
        """Negates every element."""
        return linamo.routines.math.neg(self._as_simd[d]())

    # ===--------------------------------------------------------------------===#
    # Element-wise product, quotient and power
    # ===--------------------------------------------------------------------===#
    # `*` multiplies matrices and `**` raises one to a power, so the
    # element-wise forms are spelled out, exactly as on `Matrix`.

    def mul[
        d: DType, //
    ](self, other: MatrixView[Self.Element, _]) raises -> Matrix[
        Scalar[d]
    ] where (Self.Element == Scalar[d]):
        """Multiplies element by element (the Hadamard product)."""
        return linamo.routines.math.mul(self._as_simd[d](), other._as_simd[d]())

    def mul[
        d: DType, //
    ](self, other: Self.ElementType) raises Never -> Matrix[Scalar[d]] where (
        Self.Element == Scalar[d]
    ):
        """Multiplies every element by a scalar, the same as `*`."""
        return linamo.routines.math.mul(
            self._as_simd[d](), rebind[Scalar[d]](other)
        )

    def div[
        d: DType, //
    ](self, other: MatrixView[Self.Element, _]) raises -> Matrix[
        Scalar[d]
    ] where (Self.Element == Scalar[d]):
        """Divides element by element."""
        return linamo.routines.math.div(self._as_simd[d](), other._as_simd[d]())

    def div[
        d: DType, //
    ](self, other: Self.ElementType) raises Never -> Matrix[Scalar[d]] where (
        Self.Element == Scalar[d]
    ):
        """Divides every element by a scalar, the same as `/`."""
        return linamo.routines.math.div(
            self._as_simd[d](), rebind[Scalar[d]](other)
        )

    def pow[
        d: DType, //
    ](self, other: MatrixView[Self.Element, _]) raises -> Matrix[
        Scalar[d]
    ] where (Self.Element == Scalar[d]):
        """Raises each element to the matching element of `other`."""
        return linamo.routines.math.pow(self._as_simd[d](), other._as_simd[d]())

    def pow[
        d: DType, //
    ](self, other: Self.ElementType) raises -> Matrix[Scalar[d]] where (
        Self.Element == Scalar[d]
    ):
        """Raises every element to a scalar power."""
        return linamo.routines.math.pow(
            self._as_simd[d](), rebind[Scalar[d]](other)
        )

    # ===--------------------------------------------------------------------===#
    # Scalar operands for the arithmetic dunders
    # ===--------------------------------------------------------------------===#

    def __add__[
        d: DType, //
    ](self, other: Self.ElementType) raises Never -> Matrix[Scalar[d]] where (
        Self.Element == Scalar[d]
    ):
        """Adds a scalar to every element of the view."""
        return linamo.routines.math.add(
            self._as_simd[d](), rebind[Scalar[d]](other)
        )

    def __sub__[
        d: DType, //
    ](self, other: Self.ElementType) raises Never -> Matrix[Scalar[d]] where (
        Self.Element == Scalar[d]
    ):
        """Subtracts a scalar from every element of the view."""
        return linamo.routines.math.sub(
            self._as_simd[d](), rebind[Scalar[d]](other)
        )

    def __mul__[
        d: DType, //
    ](self, other: Self.ElementType) raises Never -> Matrix[Scalar[d]] where (
        Self.Element == Scalar[d]
    ):
        """Multiplies every element by a number."""
        return linamo.routines.math.mul(
            self._as_simd[d](), rebind[Scalar[d]](other)
        )

    def __truediv__[
        d: DType, //
    ](self, other: Self.ElementType) raises Never -> Matrix[Scalar[d]] where (
        Self.Element == Scalar[d]
    ):
        """Divides every element by a number."""
        return linamo.routines.math.div(
            self._as_simd[d](), rebind[Scalar[d]](other)
        )

    def __floordiv__[
        d: DType, //
    ](self, other: Self.ElementType) raises Never -> Matrix[Scalar[d]] where (
        Self.Element == Scalar[d]
    ):
        """Floor-divides every element by a number."""
        return linamo.routines.math.floordiv(
            self._as_simd[d](), rebind[Scalar[d]](other)
        )

    def __mod__[
        d: DType, //
    ](self, other: Self.ElementType) raises Never -> Matrix[Scalar[d]] where (
        Self.Element == Scalar[d]
    ):
        """Takes every element modulo a scalar of the view."""
        return linamo.routines.math.mod(
            self._as_simd[d](), rebind[Scalar[d]](other)
        )

    def __pow__[
        d: DType, //
    ](self, exponent: Int) raises -> Matrix[Scalar[d]] where (
        Self.Element == Scalar[d]
    ):
        """Raises the viewed matrix to an integer power, as on `Matrix`."""
        return linamo.routines.linalg.matrix_power(self._as_simd[d](), exponent)

    # ===--------------------------------------------------------------------===#
    # floordiv and mod
    # ===--------------------------------------------------------------------===#
    # Element-wise, and unambiguously so: neither has a linear-algebra reading
    # that `*` and `**` could be confused with.

    def __floordiv__[
        d: DType, //
    ](self, other: MatrixView[Self.Element, _]) raises -> Matrix[
        Scalar[d]
    ] where (Self.Element == Scalar[d]):
        """Performs element-wise floor division."""
        return linamo.routines.math.floordiv(
            self._as_simd[d](), other._as_simd[d]()
        )

    def __mod__[
        d: DType, //
    ](self, other: MatrixView[Self.Element, _]) raises -> Matrix[
        Scalar[d]
    ] where (Self.Element == Scalar[d]):
        """Performs element-wise modulo."""
        return linamo.routines.math.mod(self._as_simd[d](), other._as_simd[d]())

    # ===--------------------------------------------------------------------===#
    # Reflected scalar operators
    # ===--------------------------------------------------------------------===#

    def __radd__[
        d: DType, //
    ](self, other: Self.ElementType) raises Never -> Matrix[Scalar[d]] where (
        Self.Element == Scalar[d]
    ):
        """Adds every element of the view to a scalar (`scalar + view`)."""
        return linamo.routines.math.add(
            self._as_simd[d](), rebind[Scalar[d]](other)
        )

    def __rmul__[
        d: DType, //
    ](self, other: Self.ElementType) raises Never -> Matrix[Scalar[d]] where (
        Self.Element == Scalar[d]
    ):
        """Multiplies a scalar by every element (`scalar * view`)."""
        return linamo.routines.math.mul(
            self._as_simd[d](), rebind[Scalar[d]](other)
        )

    def __rsub__[
        d: DType, //
    ](self, other: Self.ElementType) raises Never -> Matrix[Scalar[d]] where (
        Self.Element == Scalar[d]
    ):
        """Subtracts every element of the view from a scalar (`scalar - view`).
        """
        return linamo.routines.math._rsub(
            self._as_simd[d](), rebind[Scalar[d]](other)
        )

    def __rtruediv__[
        d: DType, //
    ](self, other: Self.ElementType) raises Never -> Matrix[Scalar[d]] where (
        Self.Element == Scalar[d]
    ):
        """Divides a scalar by every element of the view (`scalar / view`)."""
        return linamo.routines.math._rdiv(
            self._as_simd[d](), rebind[Scalar[d]](other)
        )

    # ===--------------------------------------------------------------------===#
    # Arbitrary-precision operands
    # ===--------------------------------------------------------------------===#
    # The counterpart of the block of the same name on `Matrix`: one more
    # overload of each operator, selected by `conforms_to(Self.Element, Numeric)`
    # where the ones above are selected by `Self.Element == Scalar[d]`.

    def __add__(
        self, other: MatrixView[Self.Element, _]
    ) raises -> Matrix[Self.Element] where conforms_to(Self.Element, Numeric):
        """Performs element-wise addition."""
        return linamo.routines.math.add(self, other)

    def __sub__(
        self, other: MatrixView[Self.Element, _]
    ) raises -> Matrix[Self.Element] where conforms_to(Self.Element, Numeric):
        """Performs element-wise subtraction."""
        return linamo.routines.math.sub(self, other)

    def __mul__(
        self, other: MatrixView[Self.Element, _]
    ) raises -> Matrix[Self.Element] where conforms_to(Self.Element, Numeric):
        """Performs matrix multiplication, the same as `@`."""
        return linamo.routines.math.matmul(self, other)

    def __matmul__(
        self, other: MatrixView[Self.Element, _]
    ) raises -> Matrix[Self.Element] where conforms_to(Self.Element, Numeric):
        """Performs matrix multiplication."""
        return linamo.routines.math.matmul(self, other)

    def __neg__(
        self,
    ) raises -> Matrix[Self.Element] where conforms_to(Self.Element, Numeric):
        """Negates every element."""
        return linamo.routines.math.neg(self)

    def __pow__(
        self, exponent: Int
    ) raises -> Matrix[Self.Element] where conforms_to(
        Self.Element, Numeric
    ) and conforms_to(Self.Element, Equatable):
        """Raises an exact or complex matrix to an integer power."""
        return linamo.routines.linalg.matrix_power(self, exponent)

    def mul(
        self, other: MatrixView[Self.Element, _]
    ) raises -> Matrix[Self.Element] where conforms_to(Self.Element, Numeric):
        """Multiplies element by element (the Hadamard product)."""
        return linamo.routines.math.mul(self, other)

    def mul(
        self, other: Self.ElementType
    ) raises -> Matrix[Self.Element] where conforms_to(Self.Element, Numeric):
        """Multiplies every element by a value, the same as `*`."""
        return linamo.routines.math.mul(self, other)

    def div(
        self, other: MatrixView[Self.Element, _]
    ) raises -> Matrix[Self.Element] where conforms_to(Self.Element, Numeric):
        """Divides element by element."""
        return linamo.routines.math.div(self, other)

    def div(
        self, other: Self.ElementType
    ) raises -> Matrix[Self.Element] where conforms_to(Self.Element, Numeric):
        """Divides every element by a value, the same as `/`."""
        return linamo.routines.math.div(self, other)

    def __add__(
        self, other: Self.ElementType
    ) raises -> Matrix[Self.Element] where conforms_to(Self.Element, Numeric):
        """Adds a value to every element of the view."""
        return linamo.routines.math.add(self, other)

    def __sub__(
        self, other: Self.ElementType
    ) raises -> Matrix[Self.Element] where conforms_to(Self.Element, Numeric):
        """Subtracts a value from every element of the view."""
        return linamo.routines.math.sub(self, other)

    def __mul__(
        self, other: Self.ElementType
    ) raises -> Matrix[Self.Element] where conforms_to(Self.Element, Numeric):
        """Multiplies every element of the view by a value."""
        return linamo.routines.math.mul(self, other)

    def __truediv__(
        self, other: Self.ElementType
    ) raises -> Matrix[Self.Element] where conforms_to(Self.Element, Numeric):
        """Divides every element of the view by a value."""
        return linamo.routines.math.div(self, other)

    def __radd__(
        self, other: Self.ElementType
    ) raises -> Matrix[Self.Element] where conforms_to(Self.Element, Numeric):
        """Adds every element of the view to a value (`value + view`)."""
        return linamo.routines.math.add(self, other)

    def __rmul__(
        self, other: Self.ElementType
    ) raises -> Matrix[Self.Element] where conforms_to(Self.Element, Numeric):
        """Multiplies a value by every element (`value * view`)."""
        return linamo.routines.math.mul(self, other)

    def __rsub__(
        self, other: Self.ElementType
    ) raises -> Matrix[Self.Element] where conforms_to(Self.Element, Numeric):
        """Subtracts every element of the view from a value (`value - view`)."""
        return linamo.routines.math._rsub(self, other)

    def __rtruediv__(
        self, other: Self.ElementType
    ) raises -> Matrix[Self.Element] where conforms_to(Self.Element, Numeric):
        """Divides a value by every element of the view (`value / view`)."""
        return linamo.routines.math._rdiv(self, other)

    # ===------------------------------------------------------------------ ===#
    # In-place operators
    # ===------------------------------------------------------------------ ===#
    # Only a writable view has them. `v += w` with a `w` that overlaps `v` is
    # rejected by the compiler, since `v` borrows the buffer exclusively.

    def __iadd__[
        d: DType, //
    ](self, other: MatrixView[Self.Element, _]) raises where (
        Self.Element == Scalar[d] and Self.origin.mut
    ):
        """Performs in-place element-wise addition with a matrix or view."""
        linamo.routines.math._elementwise_inplace[func=Scalar[d].__add__](
            self._as_simd[d](), other._as_simd[d]()
        )

    def __iadd__[
        d: DType, //
    ](self, other: Self.ElementType) where (
        Self.Element == Scalar[d] and Self.origin.mut
    ):
        """Performs in-place element-wise addition with a scalar."""
        linamo.routines.math._scalar_elementwise_inplace[
            func=Scalar[d].__add__
        ](self._as_simd[d](), rebind[Scalar[d]](other))

    def __isub__[
        d: DType, //
    ](self, other: MatrixView[Self.Element, _]) raises where (
        Self.Element == Scalar[d] and Self.origin.mut
    ):
        """Performs in-place element-wise subtraction with a matrix or view."""
        linamo.routines.math._elementwise_inplace[func=Scalar[d].__sub__](
            self._as_simd[d](), other._as_simd[d]()
        )

    def __isub__[
        d: DType, //
    ](self, other: Self.ElementType) where (
        Self.Element == Scalar[d] and Self.origin.mut
    ):
        """Performs in-place element-wise subtraction with a scalar."""
        linamo.routines.math._scalar_elementwise_inplace[
            func=Scalar[d].__sub__
        ](self._as_simd[d](), rebind[Scalar[d]](other))

    def __imul__[
        d: DType, //
    ](self, other: Self.ElementType) where (
        Self.Element == Scalar[d] and Self.origin.mut
    ):
        """Performs in-place element-wise multiplication with a scalar."""
        linamo.routines.math._scalar_elementwise_inplace[
            func=Scalar[d].__mul__
        ](self._as_simd[d](), rebind[Scalar[d]](other))

    def __itruediv__[
        d: DType, //
    ](self, other: Self.ElementType) where (
        Self.Element == Scalar[d] and Self.origin.mut
    ):
        """Performs in-place element-wise division with a scalar."""
        check_quotient[Self.Element]()
        linamo.routines.math._scalar_elementwise_inplace[
            func=Scalar[d].__truediv__
        ](self._as_simd[d](), rebind[Scalar[d]](other))

    def __ifloordiv__[
        d: DType, //
    ](self, other: MatrixView[Self.Element, _]) raises where (
        Self.Element == Scalar[d] and Self.origin.mut
    ):
        """Performs in-place element-wise floor division with a matrix or view.
        """
        linamo.routines.math._elementwise_inplace[func=Scalar[d].__floordiv__](
            self._as_simd[d](), other._as_simd[d]()
        )

    def __ifloordiv__[
        d: DType, //
    ](self, other: Self.ElementType) where (
        Self.Element == Scalar[d] and Self.origin.mut
    ):
        """Performs in-place element-wise floor division with a scalar."""
        linamo.routines.math._scalar_elementwise_inplace[
            func=Scalar[d].__floordiv__
        ](self._as_simd[d](), rebind[Scalar[d]](other))

    def __imod__[
        d: DType, //
    ](self, other: MatrixView[Self.Element, _]) raises where (
        Self.Element == Scalar[d] and Self.origin.mut
    ):
        """Performs in-place element-wise modulo with a matrix or view."""
        linamo.routines.math._elementwise_inplace[func=Scalar[d].__mod__](
            self._as_simd[d](), other._as_simd[d]()
        )

    def __imod__[
        d: DType, //
    ](self, other: Self.ElementType) where (
        Self.Element == Scalar[d] and Self.origin.mut
    ):
        """Performs in-place element-wise modulo with a scalar."""
        linamo.routines.math._scalar_elementwise_inplace[
            func=Scalar[d].__mod__
        ](self._as_simd[d](), rebind[Scalar[d]](other))

    # The same for exact and complex elements. An element allocates anyway, so
    # the result is computed first and then copied in.

    def __iadd__(
        self, other: MatrixView[Self.Element, _]
    ) raises where conforms_to(Self.Element, Numeric) and Self.origin.mut:
        """Performs in-place element-wise addition with a matrix or view."""
        self.set(linamo.routines.math.add(self, other))

    def __iadd__(
        self, other: Self.ElementType
    ) raises where conforms_to(Self.Element, Numeric) and Self.origin.mut:
        """Performs in-place element-wise addition with a value."""
        self.set(linamo.routines.math.add(self, other))

    def __isub__(
        self, other: MatrixView[Self.Element, _]
    ) raises where conforms_to(Self.Element, Numeric) and Self.origin.mut:
        """Performs in-place element-wise subtraction with a matrix or view."""
        self.set(linamo.routines.math.sub(self, other))

    def __isub__(
        self, other: Self.ElementType
    ) raises where conforms_to(Self.Element, Numeric) and Self.origin.mut:
        """Performs in-place element-wise subtraction with a value."""
        self.set(linamo.routines.math.sub(self, other))

    def __imul__(
        self, other: Self.ElementType
    ) raises where conforms_to(Self.Element, Numeric) and Self.origin.mut:
        """Performs in-place element-wise multiplication with a value."""
        self.set(linamo.routines.math.mul(self, other))

    def __itruediv__(
        self, other: Self.ElementType
    ) raises where conforms_to(Self.Element, Numeric) and Self.origin.mut:
        """Performs in-place element-wise division with a value."""
        self.set(linamo.routines.math.div(self, other))

    # ===--------------------------------------------------------------------===#
    # Comparison operators
    # ===--------------------------------------------------------------------===#
    # Element-wise `Matrix[Scalar[DType.bool]]` masks, as on `Matrix`.

    def __lt__[
        d: DType, //
    ](self, other: MatrixView[Self.Element, _]) raises -> Matrix[
        Scalar[DType.bool]
    ] where (Self.Element == Scalar[d]):
        """Element-wise less-than comparison with another matrix or view."""
        return linamo.routines.logic.less(
            self._as_simd[d](), other._as_simd[d]()
        )

    def __lt__[
        d: DType, //
    ](self, other: Self.ElementType) raises Never -> Matrix[
        Scalar[DType.bool]
    ] where (Self.Element == Scalar[d]):
        """Element-wise less-than comparison against a scalar."""
        return linamo.routines.logic.less(
            self._as_simd[d](), rebind[Scalar[d]](other)
        )

    def __le__[
        d: DType, //
    ](self, other: MatrixView[Self.Element, _]) raises -> Matrix[
        Scalar[DType.bool]
    ] where (Self.Element == Scalar[d]):
        """Element-wise less-than-or-equal comparison with another matrix or view.
        """
        return linamo.routines.logic.less_equal(
            self._as_simd[d](), other._as_simd[d]()
        )

    def __le__[
        d: DType, //
    ](self, other: Self.ElementType) raises Never -> Matrix[
        Scalar[DType.bool]
    ] where (Self.Element == Scalar[d]):
        """Element-wise less-than-or-equal comparison against a scalar."""
        return linamo.routines.logic.less_equal(
            self._as_simd[d](), rebind[Scalar[d]](other)
        )

    def __gt__[
        d: DType, //
    ](self, other: MatrixView[Self.Element, _]) raises -> Matrix[
        Scalar[DType.bool]
    ] where (Self.Element == Scalar[d]):
        """Element-wise greater-than comparison with another matrix or view."""
        return linamo.routines.logic.greater(
            self._as_simd[d](), other._as_simd[d]()
        )

    def __gt__[
        d: DType, //
    ](self, other: Self.ElementType) raises Never -> Matrix[
        Scalar[DType.bool]
    ] where (Self.Element == Scalar[d]):
        """Element-wise greater-than comparison against a scalar."""
        return linamo.routines.logic.greater(
            self._as_simd[d](), rebind[Scalar[d]](other)
        )

    def __ge__[
        d: DType, //
    ](self, other: MatrixView[Self.Element, _]) raises -> Matrix[
        Scalar[DType.bool]
    ] where (Self.Element == Scalar[d]):
        """Element-wise greater-than-or-equal comparison with another matrix or view.
        """
        return linamo.routines.logic.greater_equal(
            self._as_simd[d](), other._as_simd[d]()
        )

    def __ge__[
        d: DType, //
    ](self, other: Self.ElementType) raises Never -> Matrix[
        Scalar[DType.bool]
    ] where (Self.Element == Scalar[d]):
        """Element-wise greater-than-or-equal comparison against a scalar."""
        return linamo.routines.logic.greater_equal(
            self._as_simd[d](), rebind[Scalar[d]](other)
        )

    def __eq__[
        d: DType, //
    ](self, other: MatrixView[Self.Element, _]) raises -> Matrix[
        Scalar[DType.bool]
    ] where (Self.Element == Scalar[d]):
        """Element-wise equality comparison with another matrix or view."""
        return linamo.routines.logic.equal(
            self._as_simd[d](), other._as_simd[d]()
        )

    def __eq__[
        d: DType, //
    ](self, other: Self.ElementType) raises Never -> Matrix[
        Scalar[DType.bool]
    ] where (Self.Element == Scalar[d]):
        """Element-wise equality comparison against a scalar."""
        return linamo.routines.logic.equal(
            self._as_simd[d](), rebind[Scalar[d]](other)
        )

    def __ne__[
        d: DType, //
    ](self, other: MatrixView[Self.Element, _]) raises -> Matrix[
        Scalar[DType.bool]
    ] where (Self.Element == Scalar[d]):
        """Element-wise inequality comparison with another matrix or view."""
        return linamo.routines.logic.not_equal(
            self._as_simd[d](), other._as_simd[d]()
        )

    def __ne__[
        d: DType, //
    ](self, other: Self.ElementType) raises Never -> Matrix[
        Scalar[DType.bool]
    ] where (Self.Element == Scalar[d]):
        """Element-wise inequality comparison against a scalar."""
        return linamo.routines.logic.not_equal(
            self._as_simd[d](), rebind[Scalar[d]](other)
        )

    def __eq__(
        self, other: MatrixView[Self.Element, _]
    ) raises -> Matrix[Scalar[DType.bool]] where conforms_to(
        Self.Element, Numeric
    ) and conforms_to(Self.Element, Equatable):
        """Element-wise equality comparison with an exact or complex matrix."""
        return linamo.routines.logic.equal(self, other)

    def __eq__(
        self, other: Self.ElementType
    ) raises -> Matrix[Scalar[DType.bool]] where conforms_to(
        Self.Element, Numeric
    ) and conforms_to(Self.Element, Equatable):
        """Element-wise equality comparison against an exact or complex value.
        """
        return linamo.routines.logic.equal(self, other)

    def __ne__(
        self, other: MatrixView[Self.Element, _]
    ) raises -> Matrix[Scalar[DType.bool]] where conforms_to(
        Self.Element, Numeric
    ) and conforms_to(Self.Element, Equatable):
        """Element-wise inequality comparison with an exact or complex matrix.
        """
        return linamo.routines.logic.not_equal(self, other)

    def __ne__(
        self, other: Self.ElementType
    ) raises -> Matrix[Scalar[DType.bool]] where conforms_to(
        Self.Element, Numeric
    ) and conforms_to(Self.Element, Equatable):
        """Element-wise inequality comparison against an exact or complex value.
        """
        return linamo.routines.logic.not_equal(self, other)
