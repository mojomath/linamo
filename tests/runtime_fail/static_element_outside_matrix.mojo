"""The buffer of a static matrix is padded, so the index has to be checked."""

# EXPECT: Assert Error: `StaticMatrix` index out of bounds

import linamo as la


def main() raises:
    print(la.smatrix[2, 3]([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])[0, 3])
