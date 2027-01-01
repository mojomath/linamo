"""`A.T()` is short for `A.transpose()`, on matrices and on views."""

from std import testing

import linamo as la


def test_matrix() raises:
    var a = la.matrix[Float64]([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    var t = a.T()
    testing.assert_equal(t.nrows(), 3)
    testing.assert_equal(t.ncols(), 2)
    for i in range(3):
        for j in range(2):
            testing.assert_equal(t[i, j], a[j, i])
    testing.assert_true(la.all(a.T().T() == a))
    testing.assert_true(la.all(a.T() == a.transpose()))


def test_result_is_a_copy() raises:
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    var t = a.T()
    t[0, 1] = 9.0
    testing.assert_equal(a[1, 0], 3.0)
    a = a.T()
    testing.assert_equal(a[0, 1], 3.0)


def test_views_and_layouts() raises:
    var a = la.matrix[Float64]([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    var reversed = a[::-1, ::2]
    var t = reversed.T()
    testing.assert_equal(t.nrows(), 2)
    testing.assert_equal(t[0, 0], 4.0)
    testing.assert_equal(t[1, 0], 6.0)
    testing.assert_equal(t[1, 1], 3.0)
    testing.assert_true(la.all(la.contiguous(a, "F").T() == a.T()))
    testing.assert_equal(a.view_mut().T()[2, 1], 6.0)


def test_in_an_expression() raises:
    var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    var gram = a.T() @ a
    testing.assert_equal(gram[0, 0], 10.0)
    testing.assert_equal(gram[0, 1], 14.0)
    testing.assert_equal(gram[1, 1], 20.0)


def test_other_elements() raises:
    var z = la.zeros[la.CFloat64](1, 2)
    z[0, 1] = la.CFloat64(1.0, 2.0)
    testing.assert_equal(z.T()[1, 0].im(), 2.0)
    var b = la.zeros[la.BInt](1, 2)
    b[0, 1] = la.BInt(7)
    testing.assert_true(b.T()[1, 0] == la.BInt(7))
    testing.assert_equal(la.zeros[Float64](0, 3).T().nrows(), 3)


def main() raises:
    testing.TestSuite.discover_tests[__functions_in_module()]().run()
