# EXPECT: `/` does not take integers
"""A `StaticMatrix` refuses it as well."""

import linamo as la


def main() raises:
    var a = la.smatrix[1, 2, Int64](flat_list=[1, 2])
    print(a.div(a)[0, 0])
