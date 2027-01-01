"""
This module defines `MatrixAxisIter`, the axis iterator shared by `Matrix` and
`MatrixView`.
"""

from linamo.routines.functional import lane_count, lane_view
from linamo.types.matrix_view import MatrixView


struct MatrixAxisIter[
    mut: Bool,
    //,
    T: Copyable & Deinitable,
    origin: Origin[mut=mut],
    axis: Int = 0,
    forward: Bool = True,
](ImplicitlyCopyable, Movable, Sized):
    """Walks a matrix one row (`axis=0`) or one column (`axis=1`) at a time.

    Each step yields a `MatrixView` onto the parent buffer rather than a copy,
    so a full pass allocates nothing. The views have the iterator's `origin`:
    `rows()`, `cols()` and a plain `for` loop give a read-only one, and
    `rows_mut()` and `cols_mut()` one that is as writable as the matrix.

    Parameters:
        mut: Whether the underlying reference is mutable.
        T: The type of the matrix elements.
        origin: The origin of the matrix being iterated.
        axis: 0 to walk rows, 1 to walk columns.
        forward: True to walk from the first lane to the last, False to reverse.
    """

    comptime Element = MatrixView[Self.T, Self.origin]
    """Each step yields a view: a `1 x ncols` row or an `nrows x 1` column."""

    var _source: MatrixView[Self.T, Self.origin]
    """The matrix being walked."""
    var _index: Int
    """How many lanes have been consumed so far."""

    def __init__(out self, src: MatrixView[Self.T, Self.origin]):
        """Builds an iterator over `src`.

        Args:
            src: The view to walk. `Matrix` passes its own full-extent view, so
                both types share this one constructor.
        """
        self._source = src
        self._index = 0

    def lane_count(self) -> Int:
        """Returns the total number of lanes along the iterated axis."""
        return lane_count(self._source, 1 - Self.axis)

    def __len__(self) -> Int:
        """Returns the number of lanes still to be yielded."""
        return self.lane_count() - self._index

    def __iter__(self) -> Self:
        """Returns itself, so an iterator is usable directly in a `for` loop."""
        return self.copy()

    def __next__(mut self) raises StopIteration -> Self.Element:
        """Yields the next lane as a view and advances the cursor.

        Raises:
            StopIteration: When every lane has been yielded.
        """
        if self._index >= self.lane_count():
            raise StopIteration()
        # The cursor always counts up; `forward` only changes which lane an
        # index maps to, which keeps `__len__` direction-agnostic.
        var lane = self._index
        comptime if not Self.forward:
            lane = self.lane_count() - 1 - self._index
        self._index += 1
        return lane_view(self._source, 1 - Self.axis, lane)
