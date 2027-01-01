"""The strides of one row can wrap around to a position in the buffer."""

# EXPECT: Assert Error: `Matrix` layout overruns its buffer

import linamo as la


def main() raises:
    var data: List[Float64] = [1.0, 2.0, 3.0]
    var stride = (1 << 62) + 100
    var a = la.Matrix[Float64](data^, 1, 3, stride, stride)
    print(a[0, 1])
