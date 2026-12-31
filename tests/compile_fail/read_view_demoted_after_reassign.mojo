"""A demoted view still ends with its matrix."""

# EXPECT: use of invalidated interior reference

import linamo as la


def main() raises:
    var a = la.zeros[Float64](2, 2)
    var w = a.view_mut()
    var v: la.ReadView[Float64, _] = w.as_imm()
    a = la.zeros[Float64](1, 1)
    print(v)
