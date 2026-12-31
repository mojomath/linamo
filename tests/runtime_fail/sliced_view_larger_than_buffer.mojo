"""The constructor that slices checks the layout before it does."""

# EXPECT: Assert Error: `MatrixView` layout overruns its buffer

import linamo as la


def main() raises:
    var data: List[Float64] = [1.0, 2.0, 3.0, 4.0]
    var v = la.MatrixView(
        buffer=Span(data),
        slice_x=Slice(0, 1000),
        slice_y=Slice(0, 1),
        initial_nrows=1000,
        initial_ncols=1,
        initial_row_stride=1,
        initial_col_stride=1,
        initial_offset=0,
    )
    print(v[999, 0])
