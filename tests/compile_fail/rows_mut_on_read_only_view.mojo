"""Only a writable view has writable rows."""

# EXPECT: invalid call to 'rows_mut': violated constraint

import linamo as la


def main() raises:
    var a = la.zeros[Float64](2, 2)
    for row in a.view().rows_mut():
        row[0, 0] = 1.0
