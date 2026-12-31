"""
Sorting a matrix one lane at a time.

Sorting is not a reduction: it produces one output per input, and it needs the
whole lane in hand at once rather than an accumulator threaded through it. So
these do not go through `apply_along_axis`. Each lane is gathered into a
contiguous buffer, sorted with the standard library's sort, and written back.
Gathering is what makes a strided lane - a column of a row-major matrix, or a
row of `m[0:8:2, 1:9:2]` - cost the same as a dense one.

Every routine here requires an explicit `axis`. NumPy's default is `axis=-1`
for `sort` but a full reduction for `sum`, and carrying that inconsistency
into a library with only two dimensions would make `sort(m)` read like
`sum(m)` while meaning something entirely different.

`sort` and `argsort` allocate a result and leave the operand untouched.
`sort_inplace` takes the matrix itself by mutable reference and rewrites it
through its own strides, so a transposed or column-major matrix keeps its
layout.

Nothing here needs a dtype. Sorting asks its element type to compare and to
copy, both of which the *standard library* `Comparable` and `Copyable` already
say, so these routines are generic over the element type and work on a
`Matrix[BigInt]` as readily as a `Matrix[Float64]`.

NaNs are sorted to the end, as in NumPy. A sort only compares, and every
comparison with a NaN is false, so a plain sort cannot place a NaN: it stays
wherever it started. So the NaNs are taken out first, found with `x != x` (only
a NaN is unequal to itself), the other values are sorted, and the NaNs are put
back at the end. Element types without NaN, such as integers and `Decimal`,
never take this path.
"""

from std.builtin.sort import sort as _sort_list

from linamo.routines.functional import check_axis, lane_count, lane_view
from linamo.types.matrix import Matrix
from linamo.types.matrix_view import MatrixView


def _sort_lane[T: Copyable & Deinitable & Comparable](mut lane: List[T]):
    """Sorts one gathered lane ascending, with any NaN after the rest."""
    var has_nan = False
    for i in range(len(lane)):
        if lane[i] != lane[i]:
            has_nan = True
            break
    if not has_nan:
        _sort_list(lane)
        return

    var rest = List[T](capacity=len(lane))
    var nans = List[T]()
    for i in range(len(lane)):
        if lane[i] != lane[i]:
            nans.append(lane[i].copy())
        else:
            rest.append(lane[i].copy())
    _sort_list(rest)
    for i in range(len(nans)):
        rest.append(nans[i].copy())
    lane = rest^


def _goes_after[T: Comparable](a: T, b: T) -> Bool:
    """Whether `a` belongs after `b` in ascending order, a NaN after all."""
    if a != a:
        return b == b
    return a > b


def sort[
    T: Copyable & Deinitable & Comparable, origin: Origin[mut=False], //
](a: MatrixView[T, origin], axis: Int) raises -> Matrix[T]:
    """Returns a copy with each lane sorted ascending, NaNs last.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to sort.
        axis: The dimension to sort along. 0 sorts each column, 1 sorts each
            row.

    Returns:
        A new C-contiguous matrix of the same shape, each lane ascending.

    Raises:
        ValueError: If `axis` is neither 0 nor 1.
    """
    check_axis(axis, "sort(a, axis)")

    var result = a.to_matrix()
    sort_inplace(result, axis)
    return result^


def sort_inplace[
    T: Copyable & Deinitable & Comparable, //
](mut a: Matrix[T], axis: Int) raises:
    """Sorts each lane of a matrix ascending, in place, NaNs last.

    The matrix keeps its own strides, so a column-major or transposed matrix is
    not silently re-laid-out the way `sort` (which always returns a fresh
    C-contiguous result) would.

    Parameters:
        T: The type of the matrix elements.

    Args:
        a: The matrix to sort. Modified in place.
        axis: The dimension to sort along. 0 sorts each column, 1 sorts each
            row.

    Raises:
        ValueError: If `axis` is neither 0 nor 1.
    """
    sort_inplace(a.view_mut(), axis)


def sort_inplace[
    T: Copyable & Deinitable & Comparable, o: Origin[mut=True], //
](a: MatrixView[T, o], axis: Int) raises:
    """Sorts each lane of a writable view ascending, in place, NaNs last.

    Parameters:
        T: The type of the matrix elements.
        o: The origin of the view.

    Args:
        a: The writable view to sort, as `A.view_mut()` returns.
        axis: The dimension to sort along. 0 sorts each column, 1 sorts each
            row.

    Raises:
        ValueError: If `axis` is neither 0 nor 1.
    """
    check_axis(axis, "sort_inplace(a, axis)")

    for k in range(lane_count(a, axis)):
        var lane = lane_view(a, axis, k)
        var elements = lane.to_matrix()
        _sort_lane(elements._data)
        lane.set(elements)


def argsort[
    T: Copyable & Deinitable & Comparable, origin: Origin[mut=False], //
](a: MatrixView[T, origin], axis: Int) raises -> Matrix[Scalar[DType.int64]]:
    """Returns the indices that would sort each lane ascending, NaNs last.

    Ties keep their original relative order, and so do NaNs, so the result is
    a stable permutation and `argsort` agrees with `sort` element for element.

    Parameters:
        T: The type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to sort.
        axis: The dimension to sort along. 0 sorts each column, 1 sorts each
            row.

    Returns:
        A matrix of `int64` indices, each counted within its own lane.

    Raises:
        ValueError: If `axis` is neither 0 nor 1.
    """
    check_axis(axis, "argsort(a, axis)")
    var result = Matrix[Scalar[DType.int64]](a.nrows(), a.ncols(), a.ncols(), 1)

    var n = a.ncols()
    for k in range(lane_count(a, axis)):
        var order = _stable_order(lane_view(a, axis, k).to_matrix()._data)
        for i in range(len(order)):
            result._data[i * n + k if axis == 0 else k * n + i] = Int64(
                order[i]
            )
    return result^


def _stable_order[
    T: Copyable & Deinitable & Comparable, //
](values: List[T]) -> List[Int]:
    """Returns the stable ascending permutation of `values`, NaN last."""
    var order = List(range(len(values)))

    def before(a: Int, b: Int) {imm values} -> Bool:
        return _goes_after(values[b], values[a])

    _sort_list[stable=True](order, before)
    return order^
