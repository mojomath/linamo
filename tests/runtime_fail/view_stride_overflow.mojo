"""The offset of the last element wraps around."""

# EXPECT: Assert Error: `MatrixView` layout overruns its buffer

import linamo as la


def main() raises:
    var data: List[Float64] = [1.0, 2.0, 3.0, 4.0]
    var v = la.MatrixView(
        buffer=Span(data),
        nrows=(1 << 32) + 1,
        ncols=1,
        row_stride=1 << 32,
        col_stride=1,
        offset=0,
    )
    print(v[1, 0])
