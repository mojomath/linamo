<!--
The `mdbook:` comments in this file split it into the pages of the online
book (linamo.mojo-lang.com, built by the linamo-docs repository). A page runs
from its `page` comment to the next one; `skip` leaves a part out of the book.
GitHub does not show these comments. A new section that should be a page of
its own needs a `page` comment above its heading.
-->
<!-- mdbook: page file="introduction.md" title="Introduction" -->
# Linamo User Manual

A working guide to the library: what the types are, what you can do with them, and why a few things are spelled the way they are.

This manual is written for someone who knows NumPy and is new to Mojo. Most of Linamo can be guessed from NumPy. What cannot be guessed is when a matrix is copied, when it is only looked at, and who may write to it. [The rules in short](#the-rules-in-short) states this in seven rules, and [Views and writing](#views-and-writing) explains it.

The reference for every symbol (signature, parameters and errors) is in the docstrings; see [Generating the symbol reference](#generating-the-symbol-reference).

<!-- mdbook: skip -->

This manual is also an online book at <https://linamo.mojo-lang.com>.

- [Linamo User Manual](#linamo-user-manual)
  - [Getting started](#getting-started)
    - [A first program](#a-first-program)
    - [The element type is a type](#the-element-type-is-a-type)
  - [The rules in short](#the-rules-in-short)
  - [The matrix types](#the-matrix-types)
  - [Creating matrices](#creating-matrices)
    - [Ranges, shapes copied from another matrix, and random values](#ranges-shapes-copied-from-another-matrix-and-random-values)
    - [Parsing a matrix from text](#parsing-a-matrix-from-text)
  - [Printing a matrix](#printing-a-matrix)
    - [What a grid leaves out](#what-a-grid-leaves-out)
  - [Indexing and slicing](#indexing-and-slicing)
  - [Copying and assignment](#copying-and-assignment)
  - [Operators](#operators)
    - [Element-wise product, quotient and power](#element-wise-product-quotient-and-power)
    - [Operators as routines](#operators-as-routines)
    - [Matrix power](#matrix-power)
    - [Comparisons return masks](#comparisons-return-masks)
    - [Reflected operators](#reflected-operators)
    - [In-place operators](#in-place-operators)
  - [Comparing matrices](#comparing-matrices)
    - [Exact comparison](#exact-comparison)
    - [Approximate comparison](#approximate-comparison)
    - [Combining masks](#combining-masks)
    - [Reducing a mask to a verdict](#reducing-a-mask-to-a-verdict)
  - [Views and writing](#views-and-writing)
    - [Write to a matrix](#write-to-a-matrix)
    - [Write through a view](#write-through-a-view)
    - [Why views are read-only](#why-views-are-read-only)
    - [How long a view is valid](#how-long-a-view-is-valid)
  - [Iteration](#iteration)
  - [Reductions, searches and sorts](#reductions-searches-and-sorts)
  - [Statistics](#statistics)
  - [Writing your own functions](#writing-your-own-functions)
    - [A function that reads](#a-function-that-reads)
    - [A function that writes](#a-function-that-writes)
    - [A function that returns a matrix](#a-function-that-returns-a-matrix)
    - [A function that returns a matrix and does not raise](#a-function-that-returns-a-matrix-and-does-not-raise)
    - [A function that changes every element](#a-function-that-changes-every-element)
    - [A method that returns a view](#a-method-that-returns-a-view)
    - [A reduction of your own](#a-reduction-of-your-own)
  - [Shape and layout](#shape-and-layout)
    - [The two layouts](#the-two-layouts)
    - [Reshaping routines](#reshaping-routines)
  - [Linear algebra](#linear-algebra)
  - [SIMD access](#simd-access)
  - [NumPy interoperability](#numpy-interoperability)
  - [Errors](#errors)
    - [What this compile error means](#what-this-compile-error-means)
  - [Arbitrary-precision elements](#arbitrary-precision-elements)
    - [Which routines take which elements](#which-routines-take-which-elements)
    - [What it costs](#what-it-costs)
  - [Complex elements](#complex-elements)
    - [Writing a complex literal](#writing-a-complex-literal)
    - [The transpose is a conjugate transpose](#the-transpose-is-a-conjugate-transpose)
    - [What is not there](#what-is-not-there)
  - [StaticMatrix](#staticmatrix)
    - [Crossing over to `Matrix`](#crossing-over-to-matrix)
  - [Appendix A: how it works inside](#appendix-a-how-it-works-inside)
    - [One signature for matrices and views](#one-signature-for-matrices-and-views)
    - [Kernels and layouts](#kernels-and-layouts)
    - [Why matmul has several implementations](#why-matmul-has-several-implementations)
    - [Names of the fields](#names-of-the-fields)
    - [Constants of the printer](#constants-of-the-printer)
    - [Generating the symbol reference](#generating-the-symbol-reference)
  - [Appendix B: NuMojo interoperability](#appendix-b-numojo-interoperability)
    - [Contiguity is not required](#contiguity-is-not-required)
    - [The one rule: do not reallocate](#the-one-rule-do-not-reallocate)
  - [Appendix C: what is not here yet](#appendix-c-what-is-not-here-yet)

<!-- mdbook: end skip -->

<!-- mdbook: page file="getting-started.md" -->
## Getting started

Linamo targets Mojo `1.3.0` and MAX `>=26.8.0`, and is published to [Mojo Forge](https://forge.mojolang.org), a package channel for Mojo. Add it at the end of the `channels` list in your `pixi.toml`:

```toml
channels = ["https://conda.modular.com/max", "conda-forge", "https://forge.mojolang.org"]
```

Then add the package:

```bash
pixi add linamo
```

Mojo, MAX and [Decimo](https://github.com/forfudan/decimo) come with it, and nothing needs to be added to the import path. Each release is pinned to one Mojo minor version (v0.4.0 and v0.5.0 to Mojo 1.3, v0.3.0 to Mojo 1.2, v0.2.0 to Mojo 1.1, v0.1.0 to Mojo 1.0) and pixi picks the one that matches. Mojo Forge has v0.4.0 and later; for an earlier release, replace `https://forge.mojolang.org` by `https://repo.prefix.dev/modular-community`. To work from source, see [Install](../README.md#install) in the README.

### A first program

The following program solves a system of linear equations and checks the answer:

```mojo
import linamo as la

def main() raises:
    var A = la.matrix[Float64]([[2.0, 1.0], [1.0, 3.0]])
    var b = la.matrix[Float64]([[4.0], [7.0]])

    var x = la.solve(A, b)
    print(x)
    print(la.allclose(A @ x, b))  # True
    print(la.det(A))              # 5.0

    A[0, 0] = 9.0                 # write one element
    print(A[0, :])                # look at the first row
```

```console
Matrix[float64] 2x1
[[ 1.0 ]
 [ 2.0 ]]
True
5.0
MatrixView[float64] 1x2
[[ 9.0  1.0 ]]
```

`import linamo as la` is the only import you need. Every public type and routine is reached as `la.<name>`, and so are the element types that come from Decimo. If you prefer, `from linamo.prelude import *` gives you the name `la` and nothing else.

### The element type is a type

A matrix names its element type the way every other container does: `Matrix[Float64]`, `Matrix[Int32]`, `Matrix[la.bool_]`, just like `List[Float64]`. The scalar types have the names that Mojo gives them. The one exception is `la.bool_`, the element of a comparison mask, which is `Scalar[DType.bool]` and thus a different type from Mojo's `Bool`. `zeros`, `ones`, `eye`, `rand` and `from_string` default to `Float64`, so `la.zeros(2, 3)` is a matrix of `Float64`. `matrix`, `full`, `arange` and `diag` take the type of the numbers that you pass, so `la.arange(0, 5)` is a matrix of `Int`.

There are also two families of element types that are not Mojo scalars: the arbitrary-precision numbers from Decimo (see [Arbitrary-precision elements](#arbitrary-precision-elements)), and `la.CFloat64` and `la.CFloat32` for complex numbers (see [Complex elements](#complex-elements)). An operation exists for every element type that can do what the operation needs. For example, `sort` needs an order, and `svd` needs a square root. A table of them is in [Which routines take which elements](#which-routines-take-which-elements).

When you pass a list, you can leave the element type out, and it is then taken from the list. However, `la.matrix([[1, 2], [3, 4]])` is a matrix of integers, and `solve`, `inv` or `mean` do not compile for one, because integer division truncates. Thus, it is safer to write `la.matrix[Float64]([[1, 2], [3, 4]])`, as the examples in this manual do.

Everything in square brackets is a decision that is yours to make, such as the element type of a new matrix or the width of a SIMD load. What Linamo can work out from the arguments is not written: `la.sum(A)` is the only spelling, and `la.sum[DType.float64](A)` does not compile.

<!-- mdbook: page file="rules.md" -->
## The rules in short

1. **`A[i, j]` is one element**, for reading and for writing.
2. **`A[rows, cols]` is a view**, such as `A[0:2, 1:3]` or `A[i, :]`. It is a window on the elements of `A`: nothing is copied, and it is read-only.
3. **Only a name with `_mut` gives a writable view**: `view_mut()`, `view_mut(rows, cols)`, `rows_mut()` and `cols_mut()`. They are the same on a matrix and on a writable view.
4. **Routines and operators take a matrix or a view, and return a new matrix.** Where a second operand is combined element by element, it can also be a number. Three routines are different, as their names say: `reshape_view` and `broadcast_to` return a view, and `sort_inplace` sorts its operand.
5. **Write with `set`, `store`, `+=`** and the other in-place operators, on a matrix or on a writable view.
6. **Writing through a view, `A[i, j] = x` and `A += 1.0` keep other views valid.** Every other change to the matrix itself ends them, and the compiler reports a later use.
7. **Your own functions** take `la.ReadView[Float64, _]` to read and `var target: la.WriteView[Float64, _]` to write. Add `raises Never` if a function returns a matrix and does not raise.

The first five rules are enough for most programs. If you break rule 3, 6 or 7, the compiler tells you; see [What this compile error means](#what-this-compile-error-means).

<!-- mdbook: page file="two-types.md" -->
## The matrix types

| Type           | Owns its data | Writable                          | Cost to create |
| -------------- | ------------- | --------------------------------- | -------------- |
| `Matrix`       | yes           | yes                               | allocates      |
| `MatrixView`   | no            | only if it comes from a `_mut`    | O(1)           |
| `StaticMatrix` | yes, inline   | no                                | no allocation  |

A `Matrix` is the owner. Its elements are in one contiguous block of memory, in either row-major (C-contiguous) or column-major (Fortran-contiguous) order.

A `MatrixView` is a window on the memory of a matrix. It holds a reference to the elements, an offset, a shape and a stride for each axis, so creating one copies no elements. A view can name a block, a row, a column, or every other element.

In Python, `A[0:2, :]` of a NumPy array is also a view, but nothing in the code tells you so, and a write through it changes the original. In Linamo a view has a different type and is read-only, unless you ask for write access by name. A view also remembers, in its type, the matrix it looks at. The compiler thus keeps the matrix alive as long as a view of it is used.

`StaticMatrix` is a small third type with a fixed shape. It has [its own section](#staticmatrix).

<!-- mdbook: page file="creating.md" -->
## Creating matrices

| Call                                               | Gives you                                     |
| -------------------------------------------------- | --------------------------------------------- |
| `matrix[T](list_of_rows, order="C")`               | a matrix from nested lists                    |
| `matrix[T](flat_list=..., nrows=, ncols=, order=)` | a matrix from one flat list                   |
| `zeros[T](nrows, ncols)`                           | all zeros                                     |
| `ones[T](nrows, ncols)`                            | all ones                                      |
| `full[T](nrows, ncols, fill_value)`                | one repeated value                            |
| `eye[T](n)` / `identity[T](n)`                     | the `n x n` identity                          |
| `diag[T](values)`                                  | a square matrix with `values` on the diagonal |
| `diag(a)`                                          | the diagonal of a square `a`, as a `List`     |
| `smatrix[nrows, ncols, T](list_of_rows)`           | a `StaticMatrix`                              |
| `empty[T](nrows, ncols)`                           | uninitialized storage of that shape           |
| `zeros_like(a)` / `ones_like(a)`                   | zeros or ones shaped like `a`                 |
| `full_like(a, fill_value)` / `empty_like(a)`       | one value, or uninitialized, shaped like `a`  |
| `arange[T](stop)` / `arange[T](start, stop, step)` | a `1 x n` row of evenly spaced values         |
| `linspace[T](start, stop, num, endpoint=True)`     | a `1 x num` row from `start` to `stop`        |
| `from_list[T](flat_list, nrows, ncols, order)`     | a matrix from one flat list, positionally     |
| `from_string[T](text)`                             | a matrix parsed from a literal                |
| `rand[T](nrows, ncols, low, high)`                 | uniform random values                         |
| `randn[T](nrows, ncols, mean, stddev)`             | normally distributed random values            |
| `seed(value)` / `seed()`                           | pins `rand` and `randn`, or seeds by the time |

```mojo
import linamo as la

def main() raises:
    var A = la.matrix[Float64]([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    var B = la.matrix[Float64](
        flat_list=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], nrows=2, ncols=3
    )
    var F = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]], order="F")

    var Z = la.zeros[Float64](2, 3)
    var O = la.ones[Int32](2, 3)
    var C = la.full[Float64](2, 2, 7.5)
    var I = la.eye[Float64](3)
    var D = la.diag[Float64]([1.0, 2.0, 3.0])
```

`order` chooses the memory layout: `"C"` for row-major, `"F"` for column-major.
It changes where the elements sit in memory and nothing else — `A[i, j]` means
the same thing either way. See [Shape and layout](#shape-and-layout).

The list-taking forms raise `ValueError` on an empty list, on rows of different
lengths, on a `flat_list` whose length is not `nrows * ncols`, or on an `order`
other than `"C"` or `"F"`.

`zeros`, `ones`, `full`, `eye`, `identity` and `empty` do not raise. A negative shape is a mistake in the program and stops it. `rand` and `randn` raise `ValueError` for one.

The `[T]` can be left out, but with a list it is better to write it; see
[The element type is a type](#the-element-type-is-a-type) for the reason.

### Ranges, shapes copied from another matrix, and random values

`arange` and `linspace` return a **`1 x n` row**, because Linamo has no 1-D type
and a row is what NumPy's 1-D result prints as. `reshape(x, n, 1)` gives the
column.

```mojo
var x = la.arange[Float64](5.0)              # 1x5: 0 1 2 3 4
var y = la.arange[Float64](1.0, 2.0, 0.25)   # 1x4: 1 1.25 1.5 1.75
var d = la.arange[Int64](10, 0, -3)          # 1x4: 10 7 4 1
var t = la.linspace[Float64](0.0, 1.0, 5)    # 1x5: 0 0.25 0.5 0.75 1
var h = la.linspace[Float64](0.0, 1.0, 5, endpoint=False)
```

`arange` excludes `stop`, as Python's `range` does, and `linspace` includes it
by default — and hits it *exactly*, rather than landing a rounding error short.
`linspace` needs a floating-point element type, so write `la.linspace(0.0, 1.0, 5)` and not `la.linspace(0, 1, 5)`, which does not compile.
Both **raise rather than return an empty matrix**: `arange(5.0, 0.0)`, a zero
`step`, and `linspace(..., num=0)` are all `ValueError`, because a `1 x 0`
matrix is hardly ever what was meant.

The `*_like` family copies the shape and dtype of an existing matrix or view,
never its layout — the result is always C-contiguous, like every other owning
result. Use `astype` to change the dtype.

```mojo
var A = la.matrix[Float64]([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
var Z = la.zeros_like(A)          # 2x3 of zeros
var S = la.zeros_like(A[0:2, 1:3])  # 2x2 — a view works too
var E = la.empty[Float64](2, 2)  # contents unspecified; write before reading
```

`rand` draws uniformly from the closed interval `[low, high]`, defaulting to
`[0, 1]`. The bounds may be of any scalar type; for an integer element type
they must be whole numbers that type can hold. `randn` draws from a normal distribution, the standard one (mean 0,
standard deviation 1) by default; it needs a floating-point element type. Both
use the standard library's global generator, so `seed(n)` makes a run
reproducible:

```mojo
la.seed(42)
var R = la.rand[Float64](2, 3)         # values in [0, 1]
var Q = la.rand[Float64](3, 3, -2.0, 2.0)
var K = la.rand[Int64](2, 2, 1, 6)     # integers, both bounds included
var N = la.randn[Float64](2, 3)        # standard normal
var G = la.randn[Float64](3, 3, 10.0, 0.5)  # mean 10, standard deviation 0.5
```

### Parsing a matrix from text

`from_string` reads a literal in which elements are separated by whitespace or
commas and rows by nested brackets:

```mojo
var A = la.from_string[Float64]("[[1, 2, 3], [4, 5.5, 6]]")  # 2x3
var B = la.from_string[Float64]("[[1 2 3]\n [4 5 6]]")       # 2x3
var C = la.from_string[Float64]("1 2 3")                     # 1x3, one row
var D = la.from_string[Int32]("[1, 2, 3, 4]", 2, 2)          # shape given
```

A literal with no nesting is a single row. The second overload takes an
explicit `nrows`, `ncols` and `order`, and reads the elements, in `order`, into
the shape you asked for, whatever rows the brackets make.

Text that is not a matrix raises `ValueError`: unbalanced brackets, nesting more than two deep, rows of unequal length or without an element, an element missing before a comma, an element beside a row, text after the closing bracket, and a cell that is not a number. A line break is only whitespace, so the text of a CSV file is not a matrix of several rows. Split it into lines first, and pass a list of rows to `la.matrix`.

`from_list` is the same thing for a list you already have — the positional
spelling of the keyword-only `matrix(flat_list=..., nrows=..., ncols=...)`.

`from_string` takes the arbitrary-precision element types too:

```mojo
var E = la.from_string[la.Dec128]("[[0.1, 0.2], [0.3, 0.4]]")
var F = la.from_string[la.BDec]("[[1.5], [2.5]]")
var G = la.from_string[la.BInt]("[[170141183460469231731687303715884105728]]")
```

You can also build such a matrix from its elements, as in `la.matrix[la.Dec128]([[la.Dec128("0.1"), la.Dec128("0.2")]])`. However, a list of `Float64` is not accepted, because `0.1` would be rounded to a binary number first and arrive as 0.1000000000000000055511151231257827. From text, `0.1` is a tenth, and `la.sum(E)` above is exactly `1`. In the same way, the integer in `G` is 2^127, which no built-in integer type can hold, so it has to come from text.

<!-- mdbook: page file="printing.md" -->
## Printing a matrix

`print` writes a header line and then the grid, and so does `String(A)`. `A.__str__()` gives the grid on its own.

```mojo
var A = la.matrix[Float64](
    [[1457.2, 9.5, 1589.62], [3.25, 1626.8, 12.5], [1648.0, 1726.0, 1804.0]]
)
print(A)
```

```console
Matrix[float64] 3x3
[[ 1457.2      9.5  1589.62 ]
 [    3.25  1626.8    12.5  ]
 [ 1648.0   1726.0  1804.0  ]]
```

Cells are padded on both sides of the decimal point, so the points of a column
stand in one vertical line. This is the alignment NumPy uses, and it is what
keeps a column readable when it holds `1648.0` next to `3.25`; flush-left or
flush-right padding lines up an edge of the number rather than its scale.
Widths are measured per column, so one wide column does not stretch the rest.

The header names the type, the element type and the shape. Strides and offset
join it only when they are not the ones a freshly built matrix has:

```console
Matrix[float64] 3x3                                  # a plain matrix
MatrixView[float64] 2x2, strides (4, 1), offset 5    # a window into one
```

A view of a whole matrix prints as cleanly as the matrix does. A view of part
of one says so, which is the case where the layout is the thing worth knowing.

### What a grid leaves out

If a matrix has more than 1000 elements, only the first three and the last three rows and columns are printed. In a smaller matrix, columns are left out if a line would be wider than 88 characters. Both are marked with `...`:

```console
Matrix[float64] 40x40
[[ 0.0  0.0  0.0  ...  0.0  0.0  0.0 ]
 [ 0.0  0.0  0.0  ...  0.0  0.0  0.0 ]
 [ 0.0  0.0  0.0  ...  0.0  0.0  0.0 ]
 ...
 [ 0.0  0.0  0.0  ...  0.0  0.0  0.0 ]
 [ 0.0  0.0  0.0  ...  0.0  0.0  0.0 ]
 [ 0.0  0.0  0.0  ...  0.0  0.0  0.0 ]]
```

At least three columns are always printed, even if the line is then too wide, for example with very long `BInt` elements.

An element with a long fractional part is trimmed rather than rounded. Numbers in exponent form and complex numbers are printed in full.

```mojo
print(la.from_string[la.BDec]("[[1.0]]") / la.BDec("3.0"))
```

```console
Matrix[BigDecimal] 1x1
[[ 0.33333333… ]]
```

Only digits after the decimal point are left out, and a `…` marks the place. The integer part is always printed in full: `la.from_string[la.BInt]("[[170141183460469231731687303715884105728]]")` prints all of its 39 digits.

<!-- mdbook: page file="indexing.md" -->
## Indexing and slicing

```mojo
var A = la.matrix[Float64]([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

var x = A[1, 2]          # 6.0: a single element
A[0, 0] = 10.0           # write one element

var r = A[0, :]          # the first row, as a 1 x 3 view
var c = A[:, 1]          # the second column, as a 2 x 1 view
var v = A[0:2, 1:3]      # a 2 x 2 view, nothing copied
var s = A[0:2:2, 0:3:2]  # every other row and every other column
```

Two integers give an element, which you can read or write. If one of the two is a slice, you get a `MatrixView`, which is always read-only. Note that `A[0, :]` still has two dimensions: a row is a `1 x n` view and a column is an `n x 1` view, because Linamo has no one-dimensional type.

An index outside the matrix raises `IndexError`. On a view, the index of an element is checked against the shape of the view, and an index outside it stops the program, because element access on a view does not raise.

A single index cannot be negative, which is different from Python: `A[-1, 0]` and `A[-1, :]` raise. Write `A[A.nrows() - 1, 0]`.

Slices are as in Python: `start:stop` or `start:stop:step`, and any part may be left out or negative. For example, `A[-1:, :]` is the last row, as a view, and `A[::-1, :]` has the rows in reverse order. A step of zero raises `ValueError`. A slice of a view is relative to the view:

```mojo
var A = la.matrix[Float64]([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
var v = A[0:2, 1:3]
var inner = v[0:1, 1:2]   # 3.0: relative to v, not to A
```

Every routine accepts a view with any strides. To turn a view into a matrix of its own, call `to_matrix()`; the result is always dense and C-contiguous.

<!-- mdbook: page file="copying.md" -->
## Copying and assignment

`Matrix` is explicitly copyable but not *implicitly* copyable, so a plain
`var a = b` will not silently duplicate a buffer - the compiler rejects it and
asks you to say what you meant. `MatrixView` is implicitly copyable, because
copying one copies no elements.

| Expression              | Result                            | Cost   |
| ----------------------- | --------------------------------- | ------ |
| `var a = b`             | compile error, suggests `.copy()` | -      |
| `var a = b.copy()`      | `Matrix`, deep copy               | O(n*m) |
| `var a = b^`            | `Matrix`, moved                   | O(1)   |
| `var v = b.view()`      | `MatrixView`                      | O(1)   |
| `var v = b[a:b, c:d]`   | `MatrixView`                      | O(1)   |
| `var v2 = v`            | `MatrixView`, handle copy         | O(1)   |
| `var a = v.to_matrix()` | `Matrix`, a new one               | O(n*m) |

`copy()` on a view returns another *view* of the same data. To copy the elements into a new matrix, use `to_matrix()`.

<!-- mdbook: page file="operators.md" -->
## Operators

`Matrix` and `MatrixView` have the same operators. The right operand is a matrix, a view or a number, with the exceptions in the table, and the result is always a **new** `Matrix`:

| Operator                    | Meaning                               | Right operand            |
| --------------------------- | ------------------------------------- | ------------------------ |
| `*` `@`                     | matrix product, two names for one     | matrix, view; `*` number |
| `**`                        | matrix power, `A ** 3` is `A @ A @ A` | `Int` only               |
| `+` `-`                     | element-wise                          | matrix, view, number     |
| `/`                         | divides every element                 | number only              |
| `//` `%`                    | element-wise                          | matrix, view, number     |
| `-A`                        | negates every element                 | none                     |
| `<` `<=` `>` `>=` `==` `!=` | element-wise mask                     | matrix, view, number     |

**`*` between two matrices is the matrix product, not the element-wise one.** This is different from NumPy, and on two square matrices the wrong one gives a wrong answer rather than an error. With a number on either side, `*` scales every element, as in `A * 2.0` and `2.0 * A`.

Element-wise operations need two operands of the same shape and raise `ValueError` otherwise. There is no implicit broadcasting; use [`broadcast_to`](#shape-and-layout) to stretch an operand yourself. For example, this subtracts from every column its mean:

```mojo
var centered = A - la.broadcast_to(la.mean(A, 0), A.nrows(), A.ncols())
```

Mojo does not convert an `Int` to a `Float64` by itself, and `nrows()` is an `Int`. Thus, write `A / Float64(A.nrows())`.

The operators and `mul`, `div`, `pow`, `transpose`, `T`, `conj_transpose`, `astype`, `copy` and `to_matrix` are methods. `A.T()` is short for `A.transpose()`, as in `A.T() @ A`. Unlike NumPy's `A.T`, it takes parentheses and returns a new matrix, not a view. Everything else, such as `sum`, `reshape` or `inv`, is a routine: `la.sum(A)`.

### Element-wise product, quotient and power

`*` is taken, so these are methods and routines:

| Element-wise      | Method       | Routine        |
| ----------------- | ------------ | -------------- |
| Hadamard product  | `a.mul(b)`   | `la.mul(a, b)` |
| Quotient          | `a.div(b)`   | `la.div(a, b)` |
| Power             | `a.pow(b)`   | `la.pow(a, b)` |

Each also takes a number: `a.pow(2.0)` squares every element. An integer matrix raises `ValueError` on a negative power, which has no integer value; convert it with `astype` first.

`/`, `/=` and `div` do not compile for an integer matrix. In NumPy, `np.array([1, 2]) / 2` gives floating-point numbers, but a Mojo integer divided by an integer is again an integer, so the fractions would be lost without a word. Thus, write `A // 2` for the floor division, or `A.astype[Float64]() / 2.0` if you need the fractions. Floor division by zero gives 0 and no error.

There is no `A / B` between two matrices, because it could mean the element-wise quotient or the solution of a linear system. Write `A.div(B)` for the first and [`la.solve`](#linear-algebra) for the second.

### Operators as routines

Every operator has a routine with the same meaning: `add`, `sub`, `mul`, `div`, `floordiv`, `mod`, `neg`, `matmul`, `matrix_power`, `equal`, `not_equal`, `less`, `less_equal`, `greater` and `greater_equal`. The second operand of an element-wise routine can also be a number, for example `la.add(A, 1.0)` or `la.less(A, 0.0)`.

### Matrix power

`A ** n` multiplies `A` by itself `n` times, by repeated squaring, so `A ** 13`
costs six products rather than twelve. The exponent is an `Int`: only a whole
number of multiplications is defined, and a fractional power would need an
eigendecomposition.

```mojo
a**3   # a @ a @ a
a**1   # a
a**0   # the identity matrix
a**-1  # inv(a)
a**-2  # inv(a) @ inv(a)
```

`A` must be square, and a negative exponent additionally needs it to be
invertible; both raise `ValueError` otherwise. An integer matrix, `BInt` included,
raises on a negative exponent, since its inverse is not made of integers.

### Comparisons return masks

`A == B` is a matrix of `la.bool_` with the same shape, not a single `Bool`. To ask whether two matrices are the same, reduce the mask with `la.all(A == B)`, or use `la.allclose(A, B)` for floating-point elements. See [Comparing matrices](#comparing-matrices).

### Reflected operators

Scalars work on the left as well: `2.0 + A`, `2.0 * A`, `2.0 - A`, `2.0 / A`.
The subtraction and division forms keep the operand order you would expect --
`2.0 - A` subtracts each element from 2.0, not the reverse.

### In-place operators

`+=`, `-=`, `*=`, `/=`, `//=` and `%=` change a matrix or a writable view without allocating a new matrix (over scalar elements). The layout stays as it is.

```mojo
var A = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
var B = la.ones[Float64](2, 2)

A += B
A *= 2.0
A /= A[0, 0]         # an element of the same matrix is fine

var top = A.view_mut(Slice(0, 1), Slice(0, 2))
top += 1.0           # only the first row changes
```

On a writable view, copy such an element first: `var pivot = w[0, 0]`, then `w /= pivot`. `w /= w[0, 0]` does not compile.

`*=` and `/=` take a **number only**. A matrix on the right of `*=` would have to mean the matrix product, which cannot be computed in place. Write `A = A * B`.

A view of the same matrix on the right does not compile, because `A` would be read and written at once:

```mojo
A += A[:, :]   # does not compile
```

A matrix in a `Dict` needs a reference first, because `d["x"] += 1.0` does not
compile: write `ref m = d["x"]` and then `m += 1.0`.

<!-- mdbook: page file="comparing.md" -->
## Comparing matrices

Every comparison is element-wise and returns a `Matrix[la.bool_]` of the same shape, which is called a mask. To ask whether *all* or *any* elements are true, reduce the mask with `la.all` or `la.any`; see [Reducing a mask to a verdict](#reducing-a-mask-to-a-verdict).

### Exact comparison

The six comparisons are the operators `<`, `<=`, `>`, `>=`, `==` and `!=`. The routines `less`, `less_equal`, `greater`, `greater_equal`, `equal` and `not_equal` do the same. `==` and `!=` exist for every numeric element type, including the arbitrary-precision and complex ones; the four that need an order exist for Mojo scalars.

On floating-point elements, `==` is true only if the two values are exactly the same, and rounding usually prevents that. The next section is about this case.

### Approximate comparison

`isclose` returns the mask; `allclose` returns the single verdict.

```mojo
var A = la.matrix[Float64]([[0.1, 0.2], [0.3, 0.4]])
var C = (A * 3.0) / 3.0

print(la.all(A == C))       # False --- the round trip lost bits
print(la.allclose(A, C))    # True
print(la.isclose(A, C))     # the 2 x 2 mask behind that True
```

`allclose` is not `all(isclose(...))` written twice: it short-circuits on the
first pair that fails, so it allocates no mask.

Both take three optional keyword-only arguments, with NumPy's names and defaults:

| Argument    | Default | Meaning                                       |
| ----------- | ------- | --------------------------------------------- |
| `rtol`      | `1e-5`  | Relative tolerance, as a fraction of `abs(b)` |
| `atol`      | `1e-8`  | Absolute tolerance                            |
| `equal_nan` | `False` | Whether a NaN counts as close to a NaN        |

The test is `abs(a - b) <= atol + rtol * abs(b)`, which is **asymmetric in its
operands**: `b` is read as the reference value, so `isclose(measured, expected)`
is the order that reads right. Non-finite operands never reach that test. Two
equal infinities are close and opposite ones are not --- which is what `a == b`
already says --- and a NaN is close to nothing at all, itself included, unless
`equal_nan` is set.

The element type must be floating-point. An integer matrix is exact, so there
is nothing for a tolerance to do and `equal` is its comparison; asking anyway
is a compile-time error rather than a runtime one. `allclose` on an empty
operand is `True`, as in NumPy: no element fails.

In a test, use `la.assert_matrices_close(a, b)`: it
holds tighter defaults (`rtol=1e-7`, `atol=1e-10`), and raises with the
offending position named instead of returning `False`. `la.assert_matrices_equal(a, b)` does the same without a tolerance. Both take scalar elements only.

### Combining masks

Masks carry no `&`, `|`, `^` or `~`. The connectives are named routines:

| Routine             | True where                      |
| ------------------- | ------------------------------- |
| `logical_and(a, b)` | both operands are non-zero      |
| `logical_or(a, b)`  | either operand is non-zero      |
| `logical_xor(a, b)` | exactly one operand is non-zero |
| `logical_not(a)`    | the operand is zero             |

These are NumPy's `logical_*` family rather than its `&`: every element of a
scalar type is first read as true (non-zero) or false, so they apply to a
numeric matrix as well as to a mask. They do not take `BInt`, `Decimal` or
complex elements.

```mojo
var A = la.matrix[Float64]([[-2.0, 0.5], [1.5, 3.0]])

var inside = la.logical_and(A > 0.0, A < 2.0)   # 0 < a < 2, element-wise
print(la.any(inside))          # True
print(la.logical_not(inside))  # the complement
```

`logical_not` takes one operand and never raises. The binary three raise
`ValueError` on a shape mismatch, like every other element-wise operation, and
there is no broadcasting --- stretch an operand yourself with
[`broadcast_to`](#shape-and-layout).

The second operand of a comparison or of a connective can be a number:

```mojo
var A = la.matrix[Float64]([[0.0, 1e-12], [1.0, 2.0]])
print(la.isclose(A, 0.0))            # mask: which elements are close to zero
print(la.allclose(A - A, 0.0))       # True
print(la.logical_and(A > 0.5, True))
```

### Reducing a mask to a verdict

`all` and `any` turn a mask into a `Bool`, or into a mask one dimension
smaller when given an axis. They take a matrix of any scalar type, where every
non-zero element is true. Both short-circuit. See
[Reductions, searches and sorts](#reductions-searches-and-sorts) for the axis
form and the rest of the family.

```mojo
if la.all(A > 0.0):
    ...
print(la.any(A < 0.0, 1))   # which rows hold a negative element
```

A mask has no arithmetic, so `la.sum(mask)` does not compile. To count the true elements, convert it first:

```mojo
var above = A > 0.5
print(la.sum(above.astype[Int64]()))      # how many elements are above 0.5
print(la.sum(above.astype[Int64](), 0))   # the same for each column
```

<!-- mdbook: page file="mutating.md" title="Views and writing" -->
## Views and writing

### Write to a matrix

```mojo
var A = la.zeros[Float64](3, 3)
var src = la.ones[Float64](3, 3)

A[0, 0] = 1.0                               # one element
A.set(2.0)                                  # every element
A.set(src)                                  # copy a matrix of the same shape
A.set(Slice(0, 2), Slice(0, 2), 9.0)        # a region
A.set(Slice(0, 1), Slice(0, 3), src[1, :])  # copy a block into a region
A += 1.0                                    # every element, in place
```

`set` copies if you pass a matrix or a view, and fills if you pass a number. There is also `A.set(i, j, x)`, which writes one element as `A[i, j] = x` does.

You may ask why it is not `A[0:2, 0:2] = 9.0`, as in NumPy. The answer is that slicing returns a read-only view, and if `Matrix` had a separate `__setitem__` for this, some expressions that read two slices of one matrix would no longer compile. The region is written as `Slice(0, 2)` because `0:2` is only allowed inside square brackets.

### Write through a view

`A[0:2, 0:2]` is read-only. To write to a part of a matrix, ask for a writable view with `view_mut`:

```mojo
var A = la.zeros[Float64](4, 4)

var block = A.view_mut(Slice(0, 2), Slice(0, 2))
block.set(5.0)
block[0, 0] = 1.0
block *= 2.0

A.set(3, Slice(0, 4), 7.0)             # a part of one row
A.set(Slice(0, 2), 0, 8.0)             # a part of one column

for row in A.rows_mut():     # each row is a writable 1 x 4 view
    row[0, 0] = -1.0
print(A)
```

A writable view has the methods of a matrix that write: `set`, `store`, the in-place operators, `view_mut`, `rows_mut` and `cols_mut`. They do not compile on a read-only view, and the `_mut` methods do not compile on a read-only matrix.

| On a matrix or a view `v`          | Gives you                    | Access                                                      |
| ---------------------------------- | ---------------------------- | ----------------------------------------------------------- |
| `v[i, j]`                          | one element                  | writable if `v` is                                          |
| `v[a:b, c:d]`, `v[i, :]`, `v[:, j]` | a view                      | read-only                                                   |
| `v.view()`                         | a view of all elements       | read-only                                                   |
| `v.rows()`, `v.cols()`, `for r in v` | one view per row or column | read-only                                                   |
| `v.view_mut()`                     | a view of all elements       | writable                                                    |
| `v.view_mut(rows, cols)`           | a view of a region           | writable                                                    |
| `v.view_mut(i, cols)`, `v.view_mut(rows, j)` | a part of one row or column | writable                                           |
| `v.rows_mut()`, `v.cols_mut()`     | one view per row or column   | writable                                                    |
| `v.to_matrix()`                    | a new matrix                 | writable                                                    |

A matrix is writable if you own it (`var A = ...`) or if a function received it as a `mut` argument. Write access can be given up but never gained: there is no way from a read-only matrix or view to a writable view.

### Why views are read-only

A writable view is an **exclusive** borrow of its matrix. Mojo does not let two values that borrow the same memory be passed to one call if one of them can write. If a slice were writable whenever its matrix is, ordinary expressions would not compile:

```mojo
var a = la.matrix[Float64]([[10.0, 20.0], [1.0, 2.0]])

var d = a[0:1, :] - a[1:2, :]      # two views of `a` in one call
var p = a[0:2, 0:2] @ a[0:2, 0:2]
var c = a + a[0:2, 0:2]
```

Reading the same matrix twice is always safe, so slices are read-only and all three lines compile. Rust's `ndarray` makes the same choice with `slice()` and `slice_mut()`.

For the same reason, a writable view cannot appear twice in one expression. Use `as_imm()` to get a read-only view of it:

```mojo
var a = la.matrix[Float64]([[10.0, 20.0], [1.0, 2.0]])
var v = a.view_mut()
var c = v.as_imm() + v.as_imm()
```

### How long a view is valid

A view looks at the elements of a matrix. If the matrix gets new elements, the old ones may be freed, and the view has nothing left to look at. The compiler reports a use of the view after that:

```mojo
var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
var v = a[0:2, 0:1]
a = la.zeros[Float64](1, 1)    # the elements `v` looked at are freed here
print(v)                       # does not compile
```

```console
error: use of invalidated interior reference 'a._data["element"]'
```

The compiler does not look inside a function to see whether it keeps the elements. Therefore, passing the matrix as a `mut` argument also ends earlier views. The following table shows which changes do so:

| Earlier views stay valid                    | Earlier views end                                     |
| ------------------------------------------- | ----------------------------------------------------- |
| `a[i, j] = x`                               | `a = ...`                                             |
| `a += 1.0` and the others with a number     | `a += b` with a matrix or a view `b`                  |
| any write through `a.view_mut(...)`         | `a.set(...)`, `a.store(...)`                          |
|                                             | `la.sort_inplace(a, axis)`, `swap(a, b)`              |
|                                             | a function of yours that takes `mut m: la.Matrix[T]` |

Views that stay valid see the new values:

```mojo
var a = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
var v = a[0:2, 0:1]
a += 1.0
print(v)       # 2.0 and 4.0
```

If a view has ended, slice again after the change. If you want to keep a view across `a += b`, write `var w = a.view_mut()` and then `w += b`.

<!-- mdbook: page file="iteration.md" -->
## Iteration

Iterating over a matrix or a view gives its rows, each as a `1 x ncols` view. `rows()` does the same, and `cols()` gives the columns, each as an `nrows x 1` view. Nothing is copied.

```mojo
var A = la.matrix[Float64]([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

for row in A:
    print(la.sum(row))        # 6.0, then 15.0

for col in A.cols():
    print(la.sum(col))        # 5.0, 7.0, 9.0

for row in A.rows[False]():   # from the last row to the first
    print(row)

for var row in A.rows_mut():  # writable rows; `var` allows the `/=`
    row /= la.sum(row)
```

`len(A)` is the number of rows, so it agrees with the iteration. Use `A.size()` for the number of elements. Mojo's builtin `reversed()` only accepts containers of the standard library, so write `rows[False]()` to go backwards.

<!-- mdbook: page file="reductions.md" -->
## Reductions, searches and sorts

Every routine here comes in two forms: without an axis it reduces the whole
matrix, and with one it reduces along that axis.

**`axis` names the dimension that disappears.** `axis=0` collapses the rows and
returns a `1 x ncols` result; `axis=1` collapses the columns and returns
`nrows x 1`. This is NumPy's convention. An axis other than 0 or 1 raises
`ValueError`.

| Routine             | Whole matrix          | With an axis                      |
| ------------------- | --------------------- | --------------------------------- |
| `sum`, `prod`       | one element           | a matrix                          |
| `min`, `max`        | one element           | a matrix                          |
| `cumsum`, `cumprod` | a matrix, same shape  | a matrix, same shape              |
| `argmin`, `argmax`  | `Int`, row-major      | a matrix of `Int64`               |
| `all`, `any`        | `Bool`                | a mask                            |
| `sort`              | -                     | a matrix, same shape              |
| `argsort`           | -                     | a matrix of `Int64`, same shape   |
| `sort_inplace`      | -                     | sorts a matrix or a writable view |

```mojo
var A = la.matrix[Float64]([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

print(la.sum(A))          # 21.0
print(la.sum(A, 0))       # 1 x 3:  [5.0, 7.0, 9.0]
print(la.sum(A, 1))       # 2 x 1:  [6.0], [15.0]
print(la.max(A))          # 6.0
print(la.argmax(A))       # 5: row-major index of the largest element
print(la.all(A > 0.0))    # True

var S = la.sort(A, 1)     # each row sorted, A untouched
la.sort_inplace(A, 1)     # each row sorted, in place, layout preserved
```

`cumsum` and `cumprod` without an axis read the matrix as if flattened
row-major and return a result of the *same shape*, so it can be read back with
the original indices.

`argmin` and `argmax` break ties towards the first occurrence, as NumPy does.
`argsort` is stable: equal elements keep their relative order.

A NaN follows NumPy's rules too: `min` and `max` return NaN if any element is
NaN, `argmin` and `argmax` return the position of the first NaN, and `sort`,
`sort_inplace` and `argsort` put NaNs last. Along an axis, each rule applies to
the lanes that hold a NaN and leaves the others alone.

Reducing an empty matrix gives zero for `sum` and one for `prod`; `min` and
`max` raise `ValueError`, because there is no answer to give.

The result has the element type of the matrix. NumPy widens small integers in a sum, and Linamo does not, so the sum of an `Int8` or `UInt8` matrix can wrap around. Convert it first, as in `la.sum(A.astype[Int64]())`.

`argmin` and `argmax` along an axis give `Int64` elements, while an index is an `Int`. Thus, write `A[Int(best[0, 0]), 0]`.

All of these accept a `Matrix` or a `MatrixView` — including a strided one —
and a routine that works on `A` works unchanged on `A[0:4:2, 1:5:2]`. To sort only a part of a matrix in place, pass a writable view, as in `la.sort_inplace(A.view_mut(0, Slice(0, 3)), 1)`.

<!-- mdbook: page file="statistics.md" -->
## Statistics

`mean`, `variance` and `stddev` reduce like `sum`: without an axis over the
whole matrix, with one along that axis. `cov` and `corrcoef` go across
variables and return a `p x p` matrix.

```mojo
import linamo as la

var A = la.matrix[Float64]([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

la.mean(A)                  # 3.5
la.mean(A, 0)               # 1 x 3:  [2.5, 3.5, 4.5]
la.variance(A)              # 2.9166666666666665, the population variance
la.variance(A, ddof=1)      # 3.5, the sample variance
la.stddev(A, 1, ddof=1)     # 2 x 1:  [1.0], [1.0]

# Three observations of two variables, the second falling as the first rises.
var X = la.matrix[Float64]([[1.0, 3.0], [2.0, 2.0], [3.0, 1.0]])
la.cov(X)                   # [[1.0, -1.0], [-1.0, 1.0]]
la.corrcoef(X)              # [[1.0, -1.0], [-1.0, 1.0]]
```

Three things differ from NumPy, and the first is the one to remember:

- **The variables are the columns.** `cov(X)` of an `n_obs x n_vars` matrix is
  `n_vars x n_vars`, as in R, pandas and statsmodels. NumPy takes the rows by
  default; pass `rowvar=True` for that layout.
- **The names are `variance` and `stddev`.** `var` is a Mojo keyword and `std`
  is the root of the standard library, so neither can name a function.
- **`ddof` is keyword-only**, so `variance(A, 1)` always means `axis=1`. The
  defaults are NumPy's: 0 for `variance` and `stddev`, 1 for `cov`.
  `corrcoef` takes none, since it cancels.

An empty matrix, or `ddof` that leaves no degrees of freedom, raises
`ValueError`. In `corrcoef`, a variable with zero variance gives `NaN` in its
row and column for a floating-point type, as in NumPy, and raises for a
`Decimal` one.

The element type must be able to divide, so a floating-point matrix, a
`Decimal` or `Dec128` one, or a complex one. `mean`, `variance` and `cov` also take `Rational`, while `stddev` and `corrcoef` need a square root. An integer dtype and `BInt` are
refused at compile time, since their division truncates and a mean would be
silently wrong; `astype` turns an integer matrix into a floating-point one.
Over `Decimal` the answers are exact where the arithmetic is:

```mojo
var D = la.from_string[la.Decimal]("[[0.1, 0.2], [0.3, 0.4]]")
la.mean(D)                  # 0.25
la.variance(D)              # 0.0125
```

For a complex element the squared deviation is `|x - mean|^2`, so a variance
is real, returned as a complex number with a zero imaginary part, and `cov`
and `corrcoef` are Hermitian rather than symmetric.

<!-- mdbook: page file="own-functions.md" -->
## Writing your own functions

### A function that reads

Take the argument as `la.ReadView[Float64, _]`. The caller can then pass a matrix or a view of any kind:

```mojo
import linamo as la

def normalize(a: la.ReadView[Float64, _]) raises -> la.Matrix[Float64]:
    """Divides by the Frobenius norm."""
    return a / la.norm(a)

def main() raises:
    var A = la.matrix[Float64]([[3.0, 0.0], [4.0, 5.0]])
    print(normalize(A))         # a matrix
    print(normalize(A[:, 0]))   # its first column: 0.6 0.8
```

The `_` stands for the origin of the view (whose elements it looks at), which the compiler fills in for each call. If you write `a: la.Matrix[Float64]` instead, the function works, but it cannot take a row or a block.

To accept every scalar type, make the element type a parameter:

```mojo
import linamo as la

def spread[d: DType, //](a: la.ReadView[Scalar[d], _]) raises -> Scalar[d]:
    return la.max(a) - la.min(a)

def main() raises:
    print(spread(la.matrix[Float64]([[3.0, 9.0]])))  # 6.0
    print(spread(la.matrix[Int32]([[3, 9]])))        # 6
```

A Mojo scalar such as `Float64` does not conform to `la.Numeric`, and `BInt`, `Decimal`, `Dec128`, `Rational` and the complex types do. Thus, a function for those is a second one with the same name:

```mojo
import linamo as la

def total[T: la.Numeric, //](a: la.ReadView[T, _]) raises -> T:
    var acc = T.zero()
    for i in range(a.nrows()):
        for j in range(a.ncols()):
            acc = acc + a[i, j]
    return acc^

def main() raises:
    print(total(la.matrix[la.BInt]([[1, 2], [3, 4]])))  # 10
```

These elements are not copied implicitly. Write `var x = a[i, j].copy()` to keep one.

### A function that writes

Take a writable view as `var target: la.WriteView[Float64, _]`, and pass what `view_mut` returns:

```mojo
import linamo as la

def clear_first_row(var target: la.WriteView[Float64, _]) raises:
    target.set(Slice(0, 1), Slice(0, target.ncols()), 0.0)

def main() raises:
    var A = la.ones[Float64](3, 3)
    clear_first_row(A.view_mut())
    clear_first_row(A.view_mut(Slice(1, 3), Slice(0, 2)))   # only in this block
    print(A)
```

The `var` is needed for the in-place operators, for example `target *= 2.0`. It copies only the view, not the elements.

A function that replaces the matrix, for example with one of another shape, takes `mut m: la.Matrix[Float64]`.

### A function that returns a matrix

If the matrix is in a variable, return it with `^`, which moves it instead of copying it:

```mojo
import linamo as la

def hilbert(n: Int) raises -> la.Matrix[Float64]:
    var H = la.zeros[Float64](n, n)
    for i in range(n):
        for j in range(n):
            H[i, j] = 1.0 / Float64(i + j + 1)
    return H^

def main() raises:
    print(hilbert(3))
```

### A function that returns a matrix and does not raise

Declare such a function as `raises Never`, which means that it can be called without `try` and never raises:

```mojo
import linamo as la

def shifted(a: la.ReadView[Float64, _]) raises Never -> la.Matrix[Float64]:
    return a + 1.0

def main() raises:
    var A = la.zeros[Float64](2, 2)
    A = shifted(A)
    print(A)
```

You may wonder why this is needed. A function that cannot raise builds its result directly in the variable that it is assigned to. In `A = shifted(A)` that variable is the matrix the function is still reading, so the compiler refuses the call. With `raises Never`, or if the function raises, the result is first built elsewhere and then moved into `A`. The routines and operators of Linamo are declared in the same way.

### A function that changes every element

There are no routines such as `exp`, `log`, `sqrt` or `abs` for a whole matrix yet. Write the loop with the functions of Mojo's standard library:

```mojo
import linamo as la
from std.math import exp

def sigmoid(a: la.ReadView[Float64, _]) raises -> la.Matrix[Float64]:
    var result = la.zeros[Float64](a.nrows(), a.ncols())
    for i in range(a.nrows()):
        for j in range(a.ncols()):
            result[i, j] = 1.0 / (1.0 + exp(-a[i, j]))
    return result^

def main() raises:
    print(sigmoid(la.matrix[Float64]([[0.0, 1.0]])))
```

### A method that returns a view

A view has the origin of its matrix in its type, and `type_of` spells it for you. In the following example, a struct gives out a part of the matrix that it holds:

```mojo
import linamo as la

struct Data:
    var table: la.Matrix[Float64]

    def __init__(out self, var table: la.Matrix[Float64]):
        self.table = table^

    def features(self) raises -> type_of(self.table.view()):
        return self.table[:, 1:3]

    def features_mut(mut self) raises -> type_of(self.table.view_mut()):
        return self.table.view_mut(Slice(0, 2), Slice(1, 3))

def main() raises:
    var d = Data(la.matrix[Float64]([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    d.features_mut().set(0.0)
    print(d.features())
```

A function that returns a view of its argument `a: la.ReadView[Float64, _]` is declared with `-> type_of(a)`.

### A reduction of your own

`la.apply_along_axis` calls a function on every column (`axis=0`) or every row (`axis=1`) and collects the results. The function gets each lane as a view:

```mojo
import linamo as la

def count_positive(lane: la.ReadView[Float64, _]) -> Float64:
    var n = 0.0
    for row in lane:
        for j in range(row.ncols()):
            if row[0, j] > 0.0:
                n += 1.0
    return n

def main() raises:
    var A = la.matrix[Float64]([[1.0, -2.0], [3.0, 4.0]])
    print(la.apply_along_axis[1, count_positive](A))  # 1.0, 2.0
```

`la.fold` passes an accumulator over all elements, in the order in which they are in memory:

```mojo
import linamo as la

def add_square(acc: Float64, x: Float64) -> Float64:
    return acc + x * x

def main() raises:
    var A = la.matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
    print(la.fold[func=add_square](A, 0.0))  # 30.0
```

<!-- mdbook: page file="shape-and-layout.md" -->
## Shape and layout

### The two layouts

A `Matrix` stores its elements row-major (C-contiguous) or column-major
(Fortran-contiguous), chosen with `order` at creation. The layout changes where
the elements sit in memory and nothing about what `A[i, j]` means.

Shape and layout are readable at any time:

| Query                          | Answer                                    |
| ------------------------------ | ----------------------------------------- |
| `nrows()`, `ncols()`           | the shape                                 |
| `size()`                       | `nrows() * ncols()`                       |
| `len(m)`                       | `nrows()`, to agree with iteration        |
| `row_stride()`, `col_stride()` | the distance in memory between neighbors  |
| `offset()`                     | where the view starts in the buffer       |
| `is_c_contiguous()`            | dense and row-major                       |
| `is_f_contiguous()`            | dense and column-major                    |
| `is_row_contiguous()`          | neighbors along a row are adjacent        |
| `is_col_contiguous()`          | neighbors down a column are adjacent      |

A slice with a step, or a block of a larger matrix, is usually neither C- nor F-contiguous. Every routine accepts it. The kernels test the layout once and take a slower path if they must, so only the speed changes.

### Reshaping routines

| Routine                               | Copies? | Result                                                              |
| ------------------------------------- | ------- | ------------------------------------------------------------------- |
| `reshape(a, nrows, ncols, order="C")` | yes     | a new C-contiguous matrix, elements read and written in `order`     |
| `reshape_view(a, nrows, ncols)`       | no      | a view of the same buffer under a new shape; requires a dense input |
| `flatten(a, order="C")`               | yes     | a new `1 x size` matrix                                             |
| `resize(a, nrows, ncols)`             | yes     | the elements in row-major order, cut off or padded with zeros       |
| `contiguous(a, order="C")`            | yes     | a dense copy in the requested layout                                |
| `reorder_layout(a)`                   | yes     | a copy in the opposite layout                                       |
| `broadcast_to(a, nrows, ncols)`       | no      | size-1 dimensions stretched by zero strides                         |
| `astype[target](a)`                   | yes     | a C-contiguous copy cast to `target`                                |
| `transpose(a)`                        | yes     | a new matrix with the axes exchanged; also `a.T()`                  |

```mojo
var A = la.matrix[Float64]([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

var R = la.reshape(A, 3, 2)          # copies
var V = la.reshape_view(A, 3, 2)  # no copy, shares A's buffer
var F = la.flatten(A)                # 1 x 6
var C = la.contiguous(A[0:2:1, 0:3:2], "C")  # densify a strided view
var I = la.astype[Int32](A)    # truncates towards zero
var B = la.broadcast_to(A[0:1, :], 4, 3)  # one row read as four
```

`resize` fills the new shape with the elements in row-major order, as `numpy.resize` does, but pads with zeros rather than repeating them. Resizing the 2 x 2 matrix `1 2 / 3 4` to 3 x 3 gives `1 2 3 / 4 0 0 / 0 0 0`.

`reshape` copies the elements and `reshape_view` does not: it returns a view of the same matrix, which is kept alive as long as the view is used. It needs a dense input, because only then are the elements next to each other in memory. A strided input raises `ValueError`; pass it through `contiguous` first.

`broadcast_to` stretches an extent-1 dimension by giving it a stride of zero,
so every index along it lands on the same element. It costs nothing and shares
its buffer with the source. The result is read-only, as in NumPy, and for a
stronger reason here: several logical positions map onto one element, so a
write would be visible in places the caller did not name.

`astype` uses Mojo's `SIMD.cast`, so the usual rules apply — float to integer
truncates towards zero, and a narrowing conversion wraps.

<!-- mdbook: page file="linear-algebra.md" -->
## Linear algebra

Everything in `routines.linalg` accepts a `Matrix` or a `MatrixView` on either
side and returns owning matrices.

| Routine              | Returns              | Notes                                    |
| -------------------- | -------------------- | ---------------------------------------- |
| `transpose(a)`       | `Matrix`             | a new matrix, axes exchanged             |
| `trace(a)`           | `Scalar[d]`          | square input required                    |
| `det(a)`             | `Scalar[d]`          | via LU                                   |
| `inv(a)`             | `Matrix`             | via LU; solves `A @ X = I`               |
| `matrix_power(a, n)` | `Matrix`             | repeated squaring; what `a ** n` calls   |
| `lu(a)`              | `(L, U, piv)`        | partial pivoting, `PA = LU`              |
| `cholesky(a)`        | `Matrix` (lower `L`) | symmetric positive-definite input        |
| `qr(a)`              | `(Q, R)`             | Householder reflections, `m >= n`        |
| `solve(A, b)`        | `Matrix`             | via LU; `b` may have several columns     |
| `solve_lu(f, b)`     | `Matrix`             | `f = lu(A)`, factored once; see below    |
| `lstsq(A, b)`        | `Matrix`             | via QR; overdetermined systems, `m >= n` |
| `svd(a)`             | `(U, S, Vh)`         | one-sided Jacobi; `S` is a `List`        |
| `norm(a, ord)`       | `Scalar[d]`          | Frobenius by default; see below          |
| `cond(a)`            | `Scalar[d]`          | condition number in the 2-norm           |
| `matrix_rank(a)`     | `Int`                | singular values above `tol=`             |
| `pinv(a)`            | `Matrix`             | pseudo-inverse; any shape and rank       |
| `issymmetric(a)`     | `Bool`               | exact, or with `atol=` / `rtol=`         |

```mojo
var A = la.matrix[Float64](
    [[4.0, 12.0, -16.0], [12.0, 37.0, -43.0], [-16.0, -43.0, 98.0]]
)
var b = la.matrix[Float64]([[1.0], [2.0], [3.0]])

var x  = la.solve(A, b)
var Ai = la.inv(A)
var d  = la.det(A)
var C  = la.cholesky(A)

var L, U, piv = la.lu(A)
var Q, R = la.qr(A)
```

A routine that returns several results returns a tuple, which you unpack as in Python.

A non-square input raises `ValueError` from every routine that needs a square
one, and `cholesky` raises if the input is not positive definite.

A singular matrix gives `det` of zero, while `inv`, `solve` and a negative
`matrix_power` raise `ValueError` naming the matrix as singular. Every element
type behaves this way. "Singular" means that elimination leaves an exact zero
on U's diagonal, as in NumPy. A floating-point matrix that is singular on paper
can miss that zero by a rounding step and is then solved, with answers as large
as the rounding error makes them; the [README](../README.md) shows one.
`Decimal` misses it less often, but its quotients are rounded too: `[[1, 2, 3],
[4, 5, 6], [7, 8, 9]]` is singular, and its `det` is about `-6e-27`.

These routines divide, so `lu`, `det`, `solve`, `solve_lu`, `inv`, `cholesky`,
`qr` and `lstsq` do not compile over an integer matrix, where every quotient
would be truncated. Convert it first, as in `la.det(a.astype[Float64]())`. The
one exception is `det` over `BInt`, which is exact. `matrix_power` takes integer
matrices, and raises if the exponent is negative.

`lstsq` raises `ValueError` if a column of A is a combination of the others, up
to rounding, as there is then no single answer. `la.pinv(A) @ b` gives the
shortest one.

`norm` takes the norm's name as a string, as `contiguous` takes `order`:
`"fro"` (the default) is the Frobenius norm, `"1"` and `"-1"` the largest and
smallest column sum of absolute values, and `"inf"` and `"-inf"` the same over
the rows. On an `n x 1` matrix these are the vector norms, so `la.norm(r)` is
the Euclidean length of a residual `r`. `"2"` and `"-2"` are the largest and
smallest singular value and `"nuc"`, the nuclear norm, is their sum. These
three call `svd`, so they need a floating-point or complex matrix and cost far
more than the others. A NaN anywhere gives NaN, as in NumPy.

Note that a row such as `A[0, :]` is a `1 x n` matrix, on which `"1"` and `"inf"` change places: `la.norm(row, "1")` is the largest absolute value, and `la.norm(row, "inf")` is their sum.

```mojo
var M = la.matrix[Float64]([[1.0, -2.0, 3.0], [-4.0, 5.0, -6.0]])
print(la.norm(M))         # 9.539392014169456, sqrt(91)
print(la.norm(M, "1"))    # 9.0, the largest column sum
print(la.norm(M, "inf"))  # 15.0, the largest row sum
print(la.norm(M, "2"))    # about 9.50803, the largest singular value
```

`svd` follows `numpy.linalg.svd`: `A = U @ diag(S) @ Vh`, with the singular
values `S` non-negative and in descending order. `S` comes back as a `List`,
as the values `diag` extracts do, and `diag(S)` builds the matrix. By default
`U` is `m x m` and `Vh` is `n x n`; pass `full_matrices=False` for `m x k` and
`k x n` with `k = min(m, n)`, where the three factors multiply to `A`. The
singular vectors are unique only up to a sign, so compare `S`, or the product,
with another library, not `U` and `Vh`. A complex matrix has unitary `U` and
`Vh` and a real `S`. The method is one-sided Jacobi, which is accurate for the
small and medium matrices Linamo targets; it raises on a NaN or an infinity,
and, as NumPy does, if the iteration does not converge. Integer dtypes are
refused at compile time, as in the statistics routines.

```mojo
var A = la.matrix[Float64]([[3.0, 0.0], [0.0, -4.0], [0.0, 0.0]])
var U, S, Vh = la.svd(A)         # S is a List: descending and non-negative
print(S[0], S[1])                # 4.0 3.0
print(U.nrows(), U.ncols())      # 3 3: U is square

var U2, S2, Vh2 = la.svd(A, full_matrices=False)  # U2 is 3 x 2
print(U2 @ la.diag(S2^) @ Vh2)   # A again, to rounding
```

`cond` is the largest singular value over the smallest, which is what
`numpy.linalg.cond` gives by default. It says how much `solve` can magnify an
error in its input: about `log10(cond(A))` decimal digits are lost. It is 1 for
an orthogonal matrix, and infinity when the smallest singular value is exactly
zero. A matrix that is singular on paper usually has a smallest singular value
of rounding size instead, and a condition number of 1e16 or more in `float64`,
which says the same thing. The matrix need not be square.

```mojo
var H = la.matrix[Float64](
    [[1.0, 0.5, 1.0 / 3.0], [0.5, 1.0 / 3.0, 0.25], [1.0 / 3.0, 0.25, 0.2]]
)
print(la.cond(H))                   # 524.056777586063, a Hilbert matrix
print(la.cond(la.eye[Float64](3)))  # 1.0
print(la.cond(la.matrix[Float64]([[1.0, 0.0], [0.0, 0.0]])))  # inf
print(la.cond(la.matrix[Float64]([[1.0, 2.0], [3.0, 6.0]])))  # 2.01e17, singular
```

`matrix_rank` counts the singular values greater than `tol`. By default `tol`
is the largest singular value times `max(m, n)` times the machine epsilon, as
in `numpy.linalg.matrix_rank`, so a singular value that is only rounding error
is not counted. Pass `tol=` to draw the line elsewhere.

```mojo
var R = la.matrix[Float64](
    [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
)
print(la.matrix_rank(R))            # 2: the rows are evenly spaced
print(la.matrix_rank(R, tol=2.0))   # 1: only the largest singular value
```

`pinv` is the Moore-Penrose pseudo-inverse: `inv(A)` where that exists, and
otherwise the `n x m` matrix for which `pinv(A) @ b` is the least-squares
solution of `A x = b` of the smallest length. It is defined for any shape and
any rank, so it takes over where `solve` raises and where `lstsq` needs full
column rank. Singular values not greater than `rtol` times the largest are
treated as zero; `rtol` defaults to `max(m, n)` times the machine epsilon,
the relative threshold `matrix_rank` uses. It is at most the square root of the epsilon, which matters only for very large narrow matrices. NumPy's `pinv` defaults to the
fixed `1e-15`, so the two can differ on a matrix with a singular value between
the two cutoffs.

`cond`, `matrix_rank` and `pinv` are built on `svd`, so like it they take
floating-point and complex matrices only, and an integer matrix is refused at
compile time.

```mojo
var D = la.matrix[Float64]([[1.0, 2.0], [2.0, 4.0]])  # singular
var P = la.pinv(D)                                    # 0.04 0.08 / 0.08 0.16
print(P @ la.matrix[Float64]([[1.0], [2.0]]))         # 0.2 0.4
```

`solve(A, b)` factors A on every call. To solve for many right-hand sides,
factor once with `lu` and pass its result to `solve_lu` as it comes; each solve
then costs two triangular passes rather than a new elimination:

```mojo
var f = la.lu(A)
var x1 = la.solve_lu(f, b)
var x2 = la.solve_lu(f, b * 2.0)
```

`issymmetric` follows SciPy's `scipy.linalg.issymmetric`. The test is exact
unless `atol` or `rtol` is given, in which case a pair passes when
`|a[i, j] - a[j, i]| <= atol + rtol * |a[j, i]|`. A non-square matrix raises.
Rounding can leave a product that is symmetric on paper, such as `M @ S @
la.transpose(M)` with `S` symmetric, a few ulps short of it, which is what the
tolerances are for. A complex matrix is compared with its plain transpose,
not the conjugate one.

`trace`, `det` and `matrix_power` also take `BInt`, `Decimal`, `Dec128` and `Rational`, and
`lu`, `solve`, `solve_lu` and `inv` take the last three. `cholesky`, `qr`,
`lstsq`, `svd`, `cond`, `matrix_rank` and `pinv` take none of them, since they need a
square root. `norm` takes all but `Rational`: its sums
are exact over `BInt`, `Decimal` and `Dec128`, and `"fro"` takes `Decimal`'s square root,
though not `BInt`'s, which truncates. `issymmetric` takes all four, and over these
types it is always exact. See
[Arbitrary-precision elements](#arbitrary-precision-elements) for what division
means there.

Every routine in this section also takes complex elements. Where a real algorithm uses the transpose, the complex one uses the conjugate transpose; see [Complex elements](#complex-elements).

<!-- mdbook: page file="simd.md" -->
## SIMD access

`load[width](row, col)` reads `width` elements along a row, starting at column `col`, and returns them as a SIMD vector. `store[width](row, col, value)` writes one, on a matrix or on a writable view:

```mojo
var A = la.zeros[Float64](2, 4)
A.store[4](0, 0, SIMD[DType.float64, 4](1.0, 2.0, 3.0, 4.0))

var x = A.load[4](0, 0)
A.store[4](1, 0, x * 10.0)
print(A)
```

If the row is contiguous (`col_stride() == 1`), this is a single vector instruction; otherwise the elements are read or written one by one. The result is the same, and only the speed changes. The width must be a power of two, and a run that leaves the matrix raises `IndexError`.

<!-- mdbook: page file="numpy.md" -->
## NumPy interoperability

NumPy is not installed with Linamo. Add it with `pixi add numpy`.

```mojo
import linamo as la
from std.python import Python

def main() raises:
    var np = Python.import_module("numpy")
    var arr = np.array([[1.0, 2.0], [3.0, 4.0]])

    var A = la.from_numpy[Float64](arr)   # NumPy -> Linamo
    var back = la.to_numpy(A)             # Linamo -> NumPy
```

Both directions **copy**. The input array must be 2-D and non-empty, so write `arr.reshape(-1, 1)` for a 1-D one, and the
results are always C-contiguous regardless of the source's layout. The dtype is
not inferred from the array — name it as a parameter, and NumPy converts the
values to it, so `from_numpy[Int32]` drops the fractions of a float array
and `from_numpy[Float64]` drops the imaginary parts of a complex one. A
dtype that NumPy does not have, such as `Int128`, raises.

There is no `to_ndarray` for NuMojo. NuMojo's own `Matrix` type is gone, and
reproducing its N-dimensional array here would mean depending on it. You do not
need one to use Linamo on a NuMojo array, though — see
[NuMojo interoperability](#appendix-b-numojo-interoperability), which borrows the array's
buffer instead of copying it.

<!-- mdbook: page file="errors.md" -->
## Errors

Linamo raises Mojo `Error` values built by the constructors in
`linamo/errors.mojo`, which format themselves as a Python-style traceback:

```console
Traceback (most recent call last):
  File "./src/linamo/routines/functional.mojo", line 35, in element-wise operation
ValueError: The operands have different shapes, 2x3 and 3x2. Use `broadcast_to` to stretch a row or a column.
```

The file and line are those of the place in Linamo that raised.

| Constructor         | Raised when                                       |
| ------------------- | ------------------------------------------------- |
| `ValueError`        | shapes disagree, an axis is not 0 or 1,           |
|                     | an `order` is not `"C"`/`"F"`,                    |
|                     | a matrix is singular or not positive definite     |
| `IndexError`        | an index or a SIMD run leaves the matrix          |

Decimo raises errors of its own, for example `ZeroDivisionError` if a `Decimal` is divided by zero. Linamo raises the same for a complex number. Dividing a floating-point number by zero gives an infinity or a NaN, as in NumPy.

These are constructor *functions* returning a plain `Error`, not distinct
types, so catching is `except e:` and inspection is on the message.

Almost every routine is `raises`, because shapes are checked at run time. What can be checked at compile time, such as writing through a read-only view or `inv` of an integer matrix, is a compile error instead.

### What this compile error means

Mojo's messages about origins and overloads can be long. The following table lists the ones you are most likely to see, and what to do:

| The message contains | Typical cause | What to write |
| --- | --- | --- |
| `use of invalidated interior reference` | A view, a row or a reference to an element is used after its matrix was changed as a whole. | Slice again after the change; see [How long a view is valid](#how-long-a-view-is-valid). |
| `expression must be mutable in assignment` | `v[i, j] = x` on a read-only view, or on a row from `rows()`. Also `A[0, :] = x`. | Take the view from `view_mut`, the row from `rows_mut`. `A.set(0, Slice(0, A.ncols()), x)` |
| `expression must be mutable for in-place operator destination` | `row += 1.0` where `row` is a loop variable or an argument without `var`, or `A.view_mut(r, c) += 1.0`. | `for var row in A.rows_mut():`, `var target: la.WriteView[...]`, `var w = A.view_mut(r, c)` and then `w += 1.0`. |
| `no matching method in call to '__iadd__'` or `'set'` | `+=` or `set` on a read-only view. | The same. |
| `invalid call to 'rows_mut': violated constraint` or `no matching method in call to 'view_mut'` | A `_mut` method on a read-only view, or on a matrix that is a plain argument. | Take the argument as `mut` or as `la.WriteView`. |
| `aliasing values passed mutably to 'self' argument` | The matrix is written and read in one call, as in `A += A[:, :]`, or `w /= w[0, 0]` on a writable view. | Copy one side first: `A += A[:, :].to_matrix()`, or `var pivot = w[0, 0]`. |
| `aliasing values passed immutably to 'a' argument and constructed as a result` | `A = f(A[:, :])` with a function of yours that does not raise. | Declare `f` as `raises Never`. |
| `cannot be implicitly copied` | `var B = A`, or a matrix taken out of a tuple or a list. | `A.copy()` to copy it, `A^` to move it. Unpack a tuple, as in `var Q, R = la.qr(A)`. |
| `cannot be converted from 'Int' to 'Float64'` | An `Int`, such as `A.nrows()`, beside floating-point numbers. | `Float64(n)` |
| `member method closures are not supported; add '()' to call 'T'` or `cannot be converted from unknown overload` | `A.T` without parentheses, as in `A.T @ A` or `A @ A.T`. | `A.T()` |
| `the SIMD type must be floating point` | A fraction beside an integer matrix, as in `K * 2.0`, `1.0 / n` with an `Int`, or `isclose` on integers. | `K.astype[Float64]() * 2.0`, `1.0 / Float64(n)` |
| `` `/` does not take integers `` | `/`, `/=` or `div` on an integer matrix. | `A // 2`, or `A.astype[Float64]() / 2.0` |
| `This routine divides, and integer division truncates` | `inv`, `solve`, `det` and similar on integers. | `la.inv(A.astype[Float64]())` |
| `no matching function in call to` or `invalid call to` | An element type that the routine does not support, for example `la.max` or `la.sort` on complex numbers. | See the notes below the message: each lists a candidate and why it does not fit. |

<!-- mdbook: page file="arbitrary-precision.md" -->
## Arbitrary-precision elements

`Matrix` takes an element type, so `Matrix[BInt]`, `Matrix[Decimal]`,
`Matrix[Dec128]` and `Matrix[Rational]` are ordinary matrices holding
[Decimo](https://github.com/forfudan/decimo) numbers. They are not a separate
API: the operators and routines have the same names, and Linamo re-exports the
element types so that using them costs no second import. A few routines need
something that these numbers do not have; see
[Which routines take which elements](#which-routines-take-which-elements).

```mojo
import linamo as la         # `la.BInt` and the rest come with this line

var a = la.matrix[la.BInt]([[1, 2], [3, 4]])

a + a               # element-wise, as for any other element type
a @ a               # matrix multiplication, and `a * a` is the same call
a**2                # repeated multiplication
a.mul(a)            # element-wise, the Hadamard product
a * la.BInt(3)      # a value on either side of the operator
a.transpose()       # only moves elements
a == a              # a mask, compared exactly
la.sort(a, 1)       # only compares them
la.trace(a)         # the diagonal sum
la.det(a)           # -2, exactly
la.eye[la.BInt](3)  # asks `Numeric` for a zero and a one

la.from_string[la.BInt]("[[1, 2], [3, 4]]")  # asks `Parsable` to read it
```

Elimination is there too — `lu`, `det`, `solve`, `inv`, and `a**-1` through
them — but it wants a *decimal* or a *rational* element:

```mojo
import linamo as la

var m = la.from_string[la.Dec128]("[[4, 7], [2, 6]]")

la.det(m)                # 10.0
la.inv(m)                # 0.6 -0.7 / -0.2 0.4, exactly
m ** -1                  # the same matrix, through `matrix_power`
la.solve(m, la.from_string[la.Dec128]("[[1], [1]]"))
```

These four divide, and a `Decimal128` or `BigDecimal` quotient is rounded to
the type's precision. The answer is approximate, with more digits than
`Float64` gives: a `BigDecimal` inverse is right to about 28 significant digits.
`BigInt` division truncates, and the inverse of an integer matrix is made of
fractions, so `lu`, `solve` and `inv` do not compile over `BigInt`, and `a**-1`
raises. To solve such a system, build the matrix over `Rational` or `Decimal`. `det` does work: a determinant of integers is an integer, and it is
computed exactly.

A `Rational` is a fraction of two `BInt`, so its division is exact, and so are `lu`, `solve` and `inv` over it. For example:

```mojo
import linamo as la

def main() raises:
    var A = la.matrix[la.Rational]([[3, 2, 1], [2, 3, 1], [1, 2, 3]])
    var b = la.matrix[la.Rational]([[39], [34], [26]])
    var x = la.solve(A, b)
    print(x)                                  # 37/4, 17/4, 11/4
    print(x[0, 0] == la.Rational(37, 4))      # True
    print(la.from_string[la.Rational]("[[1/2, 0.25]]"))  # 1/2, 1/4
```

Over `Decimal`, the second element of `x` is `4.249999999999999999999999999`. However, the numerators and denominators can grow with every step of an elimination, so `Rational` is for small matrices.

The element types Linamo re-exports are exactly those that conform to
`decimo.Numeric`, under both of Decimo's spellings. All four also conform to
`decimo.Parsable`, which is what `from_string` above asks for — the two traits
are separate because the capabilities are, and a routine asks for whichever it
uses:

| Long name    | Short name | What it is                                    |
| ------------ | ---------- | --------------------------------------------- |
| `BigInt`     | `BInt`     | arbitrary-precision integer                   |
| `BigDecimal` | `BDec`     | arbitrary-precision decimal (also `Decimal`)  |
| `Decimal128` | `Dec128`   | 128-bit exact decimal                         |
| `Rational`   | `Frac`     | exact fraction of two `BInt`                  |

Decimo's `BigUInt` and `BigFloat` are not re-exported. `BigUInt` does not conform to `Numeric`, so a matrix of it can store numbers but has no arithmetic. `BigFloat` conforms to `Numeric`. Import them from `decimo` directly if you need them.

### Which routines take which elements

A "yes" stands for every type in the column. The scalars are Mojo's own types, such as `Float64` and `Int32`.

| Routines | Scalars | `BInt` | `Decimal`, `Dec128` | `Rational` | Complex |
| --- | --- | --- | --- | --- | --- |
| `+`, `-`, `-A`, `*`, `@`, `==`, `!=`, `+=`, `-=`, `*=`, `sum`, `trace`, `issymmetric` | yes | yes | yes | yes | yes |
| `norm` | see below | see below | see below | no | yes |
| `matrix`, `zeros`, `ones`, `full`, `eye`, `diag`, `from_string`, `reshape`, `flatten`, `transpose`, `contiguous`, `broadcast_to` | yes | yes | yes | yes | yes |
| `/`, `/=`, `div` | floating-point | no | yes | yes | yes |
| `det`, `matrix_power` | see below | yes | yes | yes | yes |
| `lu`, `solve`, `solve_lu`, `inv` | floating-point | no | yes | yes | yes |
| `mean`, `variance`, `cov` | floating-point | no | yes | yes | yes |
| `stddev`, `corrcoef` | floating-point | no | yes | no | yes |
| `cholesky`, `qr`, `lstsq`, `svd`, `cond`, `matrix_rank`, `pinv` | floating-point | no | no | no | yes |
| `sort`, `sort_inplace`, `argsort`, `argmin`, `argmax` | yes | yes | yes | yes | no |
| `<`, `<=`, `>`, `>=`, `min`, `max`, `prod`, `cumsum`, `cumprod`, `all`, `any` | yes | no | no | no | no |
| `//`, `%`, `pow`, `logical_*`, `isclose`, `allclose`, `astype`, `resize`, `arange`, `linspace`, `rand`, `randn`, `load`, `store`, `empty`, `fold`, `apply_along_axis`, `from_numpy`, `to_numpy`, `assert_matrices_equal`, `assert_matrices_close` | yes | no | no | no | no |

`det` does not compile over the integer dtypes. `matrix_power` does, for an exponent that is not negative. `isclose`, `allclose`, `linspace` and `randn` need a floating-point type, and `"fro"`, the default of `norm`, does not take integers or `BInt`, as it needs a square root. `"2"`, `"-2"` and `"nuc"` are only for floating-point and complex elements. A mask, whose elements are `la.bool_`, has no arithmetic.

`all(a == b)` works for every element type, because a mask has scalar elements. There is no conversion from a matrix of scalars to one of these types. Build the new matrix element by element, or from text.

`la.RoundingMode` and the constants `la.ROUND_HALF_EVEN`, `la.ROUND_DOWN` and so on are Decimo's rounding modes, for the methods of its numbers.

### What it costs

Operations on Mojo scalars use SIMD instructions. There is no such thing for an arbitrary-precision number: every `BInt` addition is a function call that may allocate, so the same operation is much slower than over `Float64`.

Decimo is needed to compile any part of Linamo, because the matrix types use its traits `Numeric` and `Parsable`. `pixi add linamo` installs it for you.

<!-- mdbook: page file="complex.md" -->
## Complex elements

`Matrix[la.CFloat64]` is an ordinary matrix of complex numbers. As with the
Decimo types, it is not a separate API: the operators and routines have the
same names. [Which routines take which elements](#which-routines-take-which-elements)
lists the few that need an order or a single number.

```mojo
import linamo as la
from linamo import CFloat64

var a = la.from_string[CFloat64]("[[1+2i, 3-1i], [2i, 4]]")

a + a                  # element-wise
a @ a                  # matrix multiplication, and `a * a` is the same call
a.mul(a)               # the Hadamard product
a**-1                  # inverts, through `inv`
la.trace(a)            # 1+2i plus 4+0i, so 5+2i
la.det(a)              # a complex determinant
la.eye[CFloat64](3)    # asks `Numeric` for a zero and a one
la.cholesky(h)         # A = L L^H, on a Hermitian positive-definite h
la.qr(a)               # a unitary Q, not merely an orthogonal one
```

In a list, every element has to be a complex number, as in `la.matrix[CFloat64]([[CFloat64(1, 2), CFloat64(3)]])`. Plain numbers such as `[[1.0, 0.0]]` are not accepted.

Two names, and two shorter ones:

| Long name        | Short name | What it is             |
| ---------------- | ---------- | ---------------------- |
| `ComplexFloat64` | `CFloat64` | a pair of `Float64`    |
| `ComplexFloat32` | `CFloat32` | a pair of `Float32`    |

Named after the components, as `Float64` is. NumPy counts the bits of the pair
and calls the first of these `complex128`, which reads as a wider component
than it has.

Beyond the arithmetic, an element carries `re()`, `im()`, `conj()`, `norm()`,
`squared_norm()`, `sqrt()` and `std()`, the last being the way back out to
`std.complex` for the functions Linamo does not re-expose. There is no
`abs(z)`: the stdlib's `Absable` requires the result to be the input's own
type, and a magnitude is real, so `|3+4i|` would be `5.0+0.0i`. Use `norm()`.

The component dtype must be floating-point. The quotient of two Gaussian
integers is not a Gaussian integer, so an integral component could not honor
`Numeric.__truediv__`.

### Writing a complex literal

The syntax is `a+bi`, which is also what a matrix prints, so the printed form
reads back in. Either part may be left out where it is implied:

```mojo
la.from_string[CFloat64]("[[1+2i, 3-1i], [2i, -i]]")
la.from_string[CFloat64]("[[1, 2i], [-i, 3.5-0.5i]]")   # a mostly-real matrix
```

| text     | value     |
| -------- | --------- |
| `1+2i`   | `1+2i`    |
| `3`      | `3+0i`    |
| `2i`     | `0+2i`    |
| `-i`     | `0-1i`    |
| `1e-3+2i`| `0.001+2i`|

A literal must contain no spaces. A matrix literal is split on whitespace as
well as on commas, so `1 + 2i` would arrive as three separate cells; the
printer emits no spaces inside a cell, which is what keeps the round trip
closed.

Note also that every entry prints both components, `2.0+0.0i` included. The
stdlib omits a zero imaginary part, which down a column gives three different
shapes for one type and makes a real-valued entry indistinguishable from a
real matrix.

### The transpose is a conjugate transpose

This is the one place where complex matrices need more than a new element type,
and it is worth knowing before reaching for `transpose`:

```mojo
la.transpose(a)        # moves elements
la.conj_transpose(a)   # moves them and negates the imaginary parts
a.conj_transpose()     # the same, as a method
```

`A @ conj_transpose(A)` is Hermitian — a real, non-negative diagonal and
conjugate off-diagonal pairs — which is the property `cholesky` and `qr` are
built on. `A @ transpose(A)` over complex elements has none of it, so the plain
transpose cannot stand in.

Conjugation is the identity on a real number, so `conj_transpose` is offered
for *every* element type and is the plain transpose for all but the complex
one. An algorithm written in terms of it stays correct over both and reads the
same in the two places. A type of your own is conjugated too if it conforms to the trait `la.Conjugable`, which asks for one method, `conj`.

### What is not there

`sort`, `argsort`, `min`, `max` and the operators `<`, `<=`, `>` and `>=` are absent for
a complex element, and will stay absent. They need an ordering, and there is
none on the complex plane; any invented one would make `a < b` mean something
no user of complex numbers expects. Sort by a real key instead — `norm()` is
usually the one meant.

Partial pivoting inside `lu`, `det`, `solve`, `inv` and `matrix_power` does
rank candidates, but it ranks them by `|re| + |im|`, which is a real number and does
have an order. That is why elimination works where sorting does not.

`isclose` and `allclose` are scalar-only, as is the SIMD `load`/`store` family:
a complex element is two lanes wide and does not fit the one-lane assumption
those make.

<!-- mdbook: page file="static-matrix.md" -->
## StaticMatrix

`StaticMatrix[T, num_rows, num_cols]` carries its shape in its type and stores
its elements in a `SIMD` register buffer rather than on the heap. Nothing is
allocated, and the shape is known to the optimizer.

```mojo
var S = la.smatrix[2, 3, Float64]([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print(S.size())            # 6
print(S[1, 2])             # 6.0
print(S.is_c_contiguous()) # False — see below
```

The buffer is padded to the next power of two in each dimension, so a `2 x 3`
matrix occupies a `2 x 4` SIMD vector and a `3 x 3` occupies `4 x 4`. That is
what makes the register storage possible, and it is why the type suits small
fixed-size matrices — the 2×2, 3×3 and 4×4 of geometry — rather than large
ones. It is also why `is_c_contiguous()` is False unless `num_cols` is already
a power of two: the row stride is the padded width, not `num_cols`.

`StaticMatrix` is the least developed of the three types. It has the shape and layout queries, element reads, printing, `+`, `-`, `@`, and `*`, `mul` and `div`. As for a `Matrix`, `*` is the matrix product. No operator takes a number. It does not have the other operators, element writes, slicing, or any of the routines. Use `Matrix` for anything beyond small fixed-size storage.

### Crossing over to `Matrix`

A `StaticMatrix` shares no operator with `Matrix` or `MatrixView`, so `M + S`
does not compile. `S.to_matrix()` copies it into a freshly allocated `Matrix`,
and from there the whole library applies:

```mojo
var S = la.smatrix[2, 2, Float64]([[1.0, 2.0], [3.0, 4.0]])
var M = la.matrix[Float64]([[10.0, 10.0], [10.0, 10.0]])

print(M + S.to_matrix())      # 11 12 / 13 14
print(la.sum(S.to_matrix()))  # 10.0
```

The conversion is explicit so that a shape mismatch between two static matrices stays a compile error: `S2x2 + S3x3` does not compile, because the shapes are in the types.

<!-- mdbook: part title="Appendices" -->
<!-- mdbook: page file="internals.md" -->
## Appendix A: how it works inside

Nothing here is needed to use the library. It is for readers who want to know why the public API has its shape, or who want to read the source.

### One signature for matrices and views

A routine takes `MatrixView` operands and nothing else, except `sort_inplace`, which also takes a `Matrix` to write to. For example, `add` has the signature `add(a, b)` with two views, and there is no overload for a matrix on either side:

```mojo
def add[d: DType, //](
    a: MatrixView[Scalar[d], _], b: MatrixView[Scalar[d], _]
) raises -> Matrix[Scalar[d]]
```

`la.add(A, B)` still compiles for two matrices, because `MatrixView` has an implicit constructor from `Matrix`. It is the same as `A.view()`, so no elements are copied. The view it makes is always read-only, even for a `var` matrix. If it were not, `la.add(A, A)` would borrow `A` twice for writing and would not compile. A second implicit constructor turns a writable view into a read-only one, so that `la.sum(w)` accepts it.

The operators work the same way. `A + B` calls `add`, and the right operand is a view, so `Matrix` and `MatrixView` need one method each, plus one for a number.

### Kernels and layouts

Below the routines are the kernels, private functions with the loops. A kernel tests once whether its operands are contiguous. If they are, it reads and writes whole SIMD vectors; if not, it follows the strides. Both ways give the same result.

Operations with the same loop share a kernel, which takes the operation as a compile-time parameter. For example, `add`, `sub`, `mul`, `div`, `floordiv`, `mod` and `pow` are one loop. The elimination routines share one body for scalar, arbitrary-precision and complex elements. `src/linamo/utils/kernels.mojo` has the few inner loops that the decompositions are built from.

### Why matmul has several implementations

The memory layout of the operands changes which loop order touches memory in
order, so matrix multiplication is written more than once:

1. The rows of B are contiguous. A row of the result is a sum of rows of B, added a vector at a time. This covers two row-major matrices.
2. The rows of A and the columns of B are contiguous. Each element of the result is a dot product. A matrix times a vector takes this path too.
3. The columns of A are contiguous. A column of the result is a sum of columns of A. This covers two column-major matrices.
4. Neither: a plain loop that follows the strides.

The dispatch happens once, before the loop, so the inner loop stays free of
tests.

On macOS, a `float32` or `float64` product of at least 2744 (14 cubed) scalar
multiplications, or 8192 for a matrix times a vector, skips all four and calls `cblas_sgemm` or `cblas_dgemm` from
Apple's Accelerate, which ships with the system and uses the matrix hardware of
Apple silicon. For large dense matrices it is about 3 to 8 times faster than
the loops above for `float64` and 6 to 15 times for `float32`; smaller products
stay with the loops, where the call would cost more than the arithmetic. BLAS
reads an operand whose rows or columns are contiguous in place, and Linamo
copies any other operand into a dense buffer first. The choice is made at
compile time, so on other systems and for other element types none of this is
compiled. Results can differ from the loops above in the last bits, because
BLAS adds the products in a different order.

### Names of the fields

The shape, the strides and the buffer of a matrix are private fields (`_nrows`, `_data` and so on), read through methods such as `nrows()`. They belong together: changing one alone would leave a matrix that reads outside its buffer. The methods are always inlined, so they cost nothing.

`unsafe_get(i, j)` reads an element without the check of the index, on a matrix or on a view. It is only for an inner loop whose indices are known to be right: a wrong one reads some other memory. A program built with `-D ASSERT=all` checks it as well.

### Constants of the printer

These constants in `linamo/utils/formatting.mojo` decide how a matrix is printed. They are fixed at compile time.

| Alias             | Default    | Governs                                        |
| ----------------- | ---------- | ---------------------------------------------- |
| `MAX_LINE_WIDTH`  | 88         | the widest line a grid may occupy              |
| `PRINT_THRESHOLD` | 1000       | the element count above which a grid is cut    |
| `EDGE_ITEMS`      | 3          | rows, and columns, kept at each end            |
| `MIN_COLS_SHOWN`  | 3          | columns shown however wide they are            |
| `MAX_FRAC_DIGITS` | 8          | digits kept after the decimal point            |
| `COLUMN_GAP`      | two spaces | what separates two cells                       |
| `EDGE_PAD`        | one space  | what separates a row's brackets from its cells |
| `ELISION`         | `...`      | the stand-in for what is not shown             |
| `TRIM_MARK`       | `…`        | the mark that ends a trimmed fraction          |

### Generating the symbol reference

```bash
pixi run mojo doc -I src src/linamo -o api.json
```

This collects every docstring of the package in one JSON file.

<!-- mdbook: page file="numojo.md" -->
## Appendix B: NuMojo interoperability

Linamo does not depend on NuMojo and ships no bridge, but it does not need one.
`MatrixView` is parametric over its origin and holds nothing but a `Span`, a
shape, two strides and an offset, so it can view *any* allocation — including
one NuMojo owns. The two functions below are the entire bridge. Paste them into
your own project, where both packages are on the import path; they copy nothing
and are `O(1)`.

```mojo
import numojo as nm
from linamo import MatrixView

def as_matrix_view[
    d: DType
](imm a: nm.NDArray[d]) raises -> MatrixView[Scalar[d], origin_of(a)]:
    """Read-only 2-D view of a NuMojo array. No data is copied."""
    if a.ndim != 2:
        raise Error("as_matrix_view: expected a 2-D NDArray")
    return MatrixView[Scalar[d], origin_of(a)](
        buffer=Span[Scalar[d], origin_of(a)](
            unsafe_ptr=a._buf.get_ptr()
            .as_imm()
            .unsafe_origin_cast[origin_of(a)](),
            length=len(a._buf),
        ),
        nrows=Int(a.shape[0]),
        ncols=Int(a.shape[1]),
        row_stride=Int(a.strides[0]),
        col_stride=Int(a.strides[1]),
        offset=a.offset,
    )

def as_matrix_view_mut[
    d: DType
](mut a: nm.NDArray[d]) raises -> MatrixView[Scalar[d], origin_of(a)]:
    """Writable 2-D view of a NuMojo array. No data is copied."""
    if a.ndim != 2:
        raise Error("as_matrix_view_mut: expected a 2-D NDArray")
    return MatrixView[Scalar[d], origin_of(a)](
        buffer=Span[Scalar[d], origin_of(a)](
            unsafe_ptr=a._buf.get_ptr().unsafe_origin_cast[origin_of(a)](),
            length=len(a._buf),
        ),
        nrows=Int(a.shape[0]),
        ncols=Int(a.shape[1]),
        row_stride=Int(a.strides[0]),
        col_stride=Int(a.strides[1]),
        offset=a.offset,
    )
```

The two libraries line up field for field, which is why this is so short.
NuMojo's strides and `offset` are counted in *elements*, exactly as Linamo's
are, and its buffer pointer is already a `Pointer[Scalar[d], ...]` — the one
thing `Span`'s unsafe constructor asks for.

Use them like any other view:

```mojo
from linamo import det, inv

def main() raises:
    var a = nm.array[nm.f64]("[[4.0, 7.0], [2.0, 6.0]]")
    var v = as_matrix_view(a)

    print(det(v))          # 10.0
    print(inv(v))
    print(v @ v)

    # Send a result back into NuMojo memory without a copy out:
    var result = nm.zeros[nm.f64](nm.Shape(2, 2))
    var w = as_matrix_view_mut(result)
    w.set(v @ v)
```

Use `as_matrix_view` by default and `as_matrix_view_mut` only to write.

### Contiguity is not required

A NuMojo array does **not** have to be contiguous. Every Linamo routine accepts any strides, and the layout only changes the speed. For a large `matmul` on views that are not contiguous, copying both operands with `la.contiguous()` first is several times faster than multiplying the views, because the copy costs less than one product. On macOS, `float32` and `float64` products do this by themselves (see [Why matmul has several implementations](#why-matmul-has-several-implementations)).

### The one rule: do not reallocate

While a view is alive, the array it borrows from must keep the same buffer.
Changing the *values* is fine — that is what `as_matrix_view_mut` is for, and
NuMojo and Linamo will simply see each other's writes. What must not happen is
anything that frees or moves the allocation: `resize()` above all, but equally
letting the array go out of scope or moving out of it with `^`.

Mojo catches some of this. Because the view carries `origin_of(a)` rather than
an untracked origin, moving the array out from under a live view is a compile
error:

```console
error: use of uninitialized value 'a'
```

However, it does not catch all of it:

```mojo
var result = nm.zeros[nm.f64](nm.Shape(2, 2))
var w = as_matrix_view_mut(result)
result.resize(nm.Shape(4, 4))    # reallocates; `w` now points at freed memory
w.set(v @ v)                     # writes into the freed block
```

This compiles, runs, prints no warning, and `result` ends up all zeros. An origin
tracks the array *handle*, not the heap block behind it, so a reallocation slips
underneath it. A view of a `Matrix` does not have this hole, because its origin
names the elements inside the matrix; an `NDArray` offers no such origin, so
code using this bridge has to keep the promise by hand.

Thus, **treat the NuMojo array as frozen in shape for as long
as the view lives.** Read it, write through it, but do not resize it, and let
the view die before the array does.

<!-- mdbook: page file="not-here-yet.md" -->
## Appendix C: what is not here yet

This manual documents what exists. The
[roadmap](ROADMAP.md) tracks what does not; the larger gaps as of this writing
are:

- **Element-wise mathematics**: `exp`, `log`, `sqrt`, `abs`, `round`, the trigonometric and hyperbolic functions, and the predicates `isnan`, `isposinf` and `isneginf`.
- **Linear algebra**: eigenvalues and eigenvectors.

Each of these only *adds* a signature, so none of them will change anything
written against this version.

`StaticMatrix` is likewise a partial type; see
[StaticMatrix](#staticmatrix).
