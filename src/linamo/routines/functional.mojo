"""
Generic traversal of a matrix, and of one axis of a matrix.

Every reduction in the library is the same walk with a different accumulator,
so the walk is written once, here, and `sum`, `prod`, `min` and `max` supply
only a kernel. `all` and `any` stop at the first element that decides, so they
have their own loop.

`fold` reduces a whole view to one scalar, one element after another in memory
order, and `apply_along_axis` calls a function on every row or column. These two
are for the user's own reductions.

The library's own go through `fold_simd` and `fold_axis`, which take a kernel
that works on a whole vector at a time. They are faster, but the kernel has to
be associative and commutative, since the elements are not taken in order.

A note on what `axis` means, because the two indices run opposite ways. `axis`
follows NumPy: it names the dimension that is *reduced away*. Reducing axis 0
collapses the rows, so the result has one entry per column and the traversal
walks columns - `MatrixAxisIter` axis `1`. The inversion happens once, in
`apply_along_axis` and `lane_view`, and nothing above this module sees it.
"""

from linamo.errors import ValueError
from linamo.types.matrix import Matrix
from linamo.types.matrix_iter import MatrixAxisIter
from linamo.types.matrix_view import MatrixView
from linamo.utils.element import native_width


def check_same_shape(a: MatrixView, b: MatrixView) raises:
    """Raises if the operands of an element-wise operation differ in shape."""
    if a.nrows() != b.nrows() or a.ncols() != b.ncols():
        raise ValueError(
            function="element-wise operation",
            message=String(
                "The operands have different shapes, ",
                a.nrows(),
                "x",
                a.ncols(),
                " and ",
                b.nrows(),
                "x",
                b.ncols(),
                ". Use `broadcast_to` to stretch a row or a column.",
            ),
        )


def check_axis(axis: Int, function: String) raises:
    """Raises unless `axis` is 0 or 1."""
    if axis != 0 and axis != 1:
        raise ValueError(function=function, message="Axis must be 0 or 1.")


def accumulator_dtype[dtype: DType]() -> DType:
    """The dtype to add up `dtype` in: float64 for the narrower floats, whose
    rounding errors would otherwise show in the result of a long sum."""
    if dtype.is_floating_point():
        return DType.float64
    return dtype


def fold[
    dtype: DType,
    acc_dtype: DType,
    origin: Origin[mut=False],
    //,
    func: def(Scalar[acc_dtype], Scalar[dtype]) thin -> Scalar[acc_dtype],
](v: MatrixView[Scalar[dtype], origin], init: Scalar[acc_dtype]) -> Scalar[
    acc_dtype
]:
    """Reduces every element of a view to a single scalar.

    The accumulator is threaded left to right in memory order, so `func` should
    be associative and commutative if the result is not to depend on the layout.

    Parameters:
        dtype: The data type of the matrix elements.
        origin: The origin of the view.
        func: The accumulator, called as `func(accumulator, element)`.

    Args:
        v: The view to reduce.
        init: The starting value of the accumulator, and the result for an
            empty view.

    Returns:
        The accumulated scalar.

    Notes:

    The two fast paths walk consecutive addresses and index the span directly,
    skipping the multiply that `v[i, j]` performs per element. They are
    selected by `is_row_contiguous` / `is_col_contiguous`, the weaker of the
    two contiguity tests: a lane taken out of a larger matrix has a unit stride
    along its own extent but says nothing about the other, which is exactly
    what these need.
    """
    var acc = init

    if v.is_row_contiguous():
        for i in range(v.nrows()):
            var base = v.offset() + i * v.row_stride()
            for j in range(v.ncols()):
                acc = func(acc, v._data[base + j])
    elif v.is_col_contiguous():
        for j in range(v.ncols()):
            var base = v.offset() + j * v.col_stride()
            for i in range(v.nrows()):
                acc = func(acc, v._data[base + i])
    else:
        for i in range(v.nrows()):
            for j in range(v.ncols()):
                acc = func(acc, v[i, j])

    return acc


def lane_count(a: MatrixView, axis: Int) -> Int:
    """Returns how many lanes reducing `axis` leaves."""
    return a.ncols() if axis == 0 else a.nrows()


def lane_view[
    T: Copyable & Deinitable, origin: Origin, //
](a: MatrixView[T, origin], axis: Int, lane: Int) -> MatrixView[T, origin]:
    """Returns the lane that reducing `axis` collapses into element `lane`: a
    column for axis 0, a row for axis 1."""
    var by_rows = axis == 1
    return MatrixView(
        buffer=a._data,
        nrows=1 if by_rows else a.nrows(),
        ncols=a.ncols() if by_rows else 1,
        row_stride=a.row_stride(),
        col_stride=a.col_stride(),
        offset=a.offset()
        + lane * (a.row_stride() if by_rows else a.col_stride()),
    )


def fold_simd[
    dtype: DType,
    acc_dtype: DType,
    //,
    func: def[w: Int](SIMD[acc_dtype, w], SIMD[acc_dtype, w]) thin -> SIMD[
        acc_dtype, w
    ],
](v: MatrixView[Scalar[dtype], _], identity: Scalar[acc_dtype]) -> Scalar[
    acc_dtype
]:
    """Reduces every element of a view to one scalar, a vector at a time.

    Parameters:
        dtype: The data type of the matrix elements.
        acc_dtype: The data type to accumulate in. Elements are converted to it.
        func: Combines two values. Must be associative and commutative.

    Args:
        v: The view to reduce.
        identity: The value that `func` leaves every other value unchanged by,
            and the result for an empty view.

    Returns:
        The combined value.
    """
    var acc = identity
    if v.is_row_contiguous() or v.is_col_contiguous():
        comptime w = 4 * native_width[dtype]()
        var by_rows = v.is_row_contiguous()
        var lanes = v.nrows() if by_rows else v.ncols()
        var length = v.ncols() if by_rows else v.nrows()
        var stride = v.row_stride() if by_rows else v.col_stride()
        var wide = SIMD[acc_dtype, w](identity)
        for lane in range(lanes):
            var ptr = v._data.unsafe_ptr().unsafe_offset(
                v.offset() + lane * stride
            )
            var k = 0
            while k + w <= length:
                wide = func[w](
                    wide,
                    ptr.unsafe_load[width=w](k).cast[acc_dtype](),
                )
                k += w
            while k < length:
                acc = func[1](acc, ptr.unsafe_load(k).cast[acc_dtype]())
                k += 1
        if length >= w:
            comptime for i in range(w):
                acc = func[1](acc, wide[i])
    else:
        for i in range(v.nrows()):
            for j in range(v.ncols()):
                acc = func[1](acc, v[i, j].cast[acc_dtype]())
    return acc


def fold_axis[
    dtype: DType,
    acc_dtype: DType,
    origin: Origin[mut=False],
    //,
    func: def[w: Int](SIMD[acc_dtype, w], SIMD[acc_dtype, w]) thin -> SIMD[
        acc_dtype, w
    ],
](
    a: MatrixView[Scalar[dtype], origin],
    axis: Int,
    identity: Scalar[acc_dtype],
) -> List[Scalar[acc_dtype]]:
    """Reduces every column (axis 0) or every row (axis 1) as `fold_simd` does.

    Columns whose elements are not adjacent in memory are reduced together, one
    row at a time. Walking down one column after another would touch a new cache
    line for every element.

    Parameters:
        dtype: The data type of the matrix elements.
        acc_dtype: The data type to accumulate in.
        origin: The origin of the operand.
        func: Combines two values. Must be associative and commutative.

    Args:
        a: The matrix or view to reduce.
        axis: The dimension to remove, 0 or 1.
        identity: As in `fold_simd`.

    Returns:
        One value for every lane.
    """
    if axis == 1 or not a.is_row_contiguous():
        var lanes = a.nrows() if axis == 1 else a.ncols()
        var result = List[Scalar[acc_dtype]](capacity=lanes)
        for k in range(lanes):
            result.append(fold_simd[func=func](lane_view(a, axis, k), identity))
        return result^

    var result = List[Scalar[acc_dtype]](length=a.ncols(), fill=identity)
    var acc = result.unsafe_ptr()
    comptime native = native_width[dtype]()
    for i in range(a.nrows()):
        var row = a._data.unsafe_ptr().unsafe_offset(
            a.offset() + i * a.row_stride()
        )
        var j = 0
        comptime for step in range(3):
            comptime w = [4 * native, native, 1][step]
            while j + w <= a.ncols():
                acc.unsafe_store(
                    j,
                    func[w](
                        acc.unsafe_load[width=w](j),
                        row.unsafe_load[width=w](j).cast[acc_dtype](),
                    ),
                )
                j += w
    return result^


def sum_squares[
    dtype: DType, acc_dtype: DType, //
](v: MatrixView[Scalar[dtype], _], center: Scalar[acc_dtype]) -> Scalar[
    acc_dtype
]:
    """Adds up `(x - center)^2` over a view, a vector at a time."""
    var acc = Scalar[acc_dtype](0)
    if not (v.is_row_contiguous() or v.is_col_contiguous()):
        for i in range(v.nrows()):
            for j in range(v.ncols()):
                var x = v[i, j].cast[acc_dtype]() - center
                acc += x * x
        return acc
    comptime w = 4 * native_width[dtype]()
    var by_rows = v.is_row_contiguous()
    var lanes = v.nrows() if by_rows else v.ncols()
    var length = v.ncols() if by_rows else v.nrows()
    var stride = v.row_stride() if by_rows else v.col_stride()
    var wide = SIMD[acc_dtype, w](0)
    for lane in range(lanes):
        var ptr = v._data.unsafe_ptr().unsafe_offset(v.offset() + lane * stride)
        var k = 0
        while k + w <= length:
            var x = ptr.unsafe_load[width=w](k).cast[acc_dtype]() - center
            wide += x * x
            k += w
        while k < length:
            var x = ptr.unsafe_load(k).cast[acc_dtype]() - center
            acc += x * x
            k += 1
    return acc + wide.reduce_add()


def lanes_to_matrix[
    T: Copyable & Deinitable, //
](var values: List[T], axis: Int) -> Matrix[T]:
    """Shapes one value per lane as `1 x n` for axis 0, `n x 1` for axis 1."""
    var n = len(values)
    if axis == 0:
        return Matrix[T](values^, 1, n)
    return Matrix[T](values^, n, 1)


def lanes_to_matrix[
    acc_dtype: DType, //, dtype: DType
](var values: List[Scalar[acc_dtype]], axis: Int) -> Matrix[Scalar[dtype]]:
    """Does the same, and converts the values to `dtype`."""
    comptime if acc_dtype == dtype:
        return lanes_to_matrix(rebind_var[List[Scalar[dtype]]](values^), axis)
    var data = List[Scalar[dtype]](capacity=len(values))
    for value in values:
        data.append(value.cast[dtype]())
    return lanes_to_matrix(data^, axis)


def apply_along_axis[
    dtype: DType,
    origin: Origin[mut=False],
    //,
    axis: Int,
    func: def[o: Origin[mut=False]](
        MatrixView[Scalar[dtype], o]
    ) thin -> Scalar[dtype],
](a: MatrixView[Scalar[dtype], origin]) raises -> Matrix[Scalar[dtype]] where (
    axis == 0 or axis == 1
):
    """Applies a lane kernel along one axis, collecting the results.

    Each lane is handed to `func` as a view onto the original buffer; nothing
    is copied, and a lane of a strided matrix is itself just a strided view.

    Parameters:
        dtype: The data type of the matrix elements.
        origin: The origin of the input view, which is read-only.
        axis: The dimension reduced away. 0 collapses the rows and yields a
            `1 x ncols` result; 1 collapses the columns and yields `nrows x 1`.
        func: The per-lane kernel, taking a lane view and returning one scalar.

    Args:
        a: The matrix or view to walk.

    Returns:
        A new `1 x ncols` matrix for `axis=0`, or `nrows x 1` for `axis=1`.

    Notes:

    `axis` is a compile-time parameter so the traversal can be specialised and
    so a wrong value is a build error rather than a raise. The reductions of
    the library, such as `sum`, take `axis` at run time.
    """
    # `axis` names the dimension to remove; the iterator names the dimension to
    # walk. They are complements.
    var values = List[Scalar[dtype]](capacity=lane_count(a, axis))
    for lane in MatrixAxisIter[axis=1 - axis](a):
        values.append(func(lane))
    return lanes_to_matrix(values^, axis)
