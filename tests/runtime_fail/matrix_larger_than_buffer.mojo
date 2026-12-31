"""Four elements cannot back a 40 x 40 matrix."""

# EXPECT: Assert Error: `Matrix` layout overruns its buffer

import linamo as la


def main() raises:
    var data: List[Float64] = [1.0, 2.0, 3.0, 4.0]
    var a = la.Matrix[Float64](
        buffer=data^, nrows=40, ncols=40, row_stride=40, col_stride=1
    )
    print(a[39, 39])
