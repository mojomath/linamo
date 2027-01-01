# Linamo changelog

This is a list of changes for the Linamo package.

## Unreleased

### ⭐️ New

1. **`A.T()`** is short for `A.transpose()`, on matrices and views. It returns a new matrix and does not conjugate complex elements.

## 20270101 (v0.5.0)

Linamo v0.5.0 fixes wrong results in elimination, sums and conversions, gives matrices and views the same interface, and makes the decompositions, solvers and reductions several times faster. It adds `cond`, `matrix_rank`, `pinv` and the element type `la.Rational`, and needs Mojo v1.3.0, as v0.4.0 does. If your `pixi.toml` has `linamo = ">=0.4.0,<0.5"`, run `pixi upgrade linamo` to get this release, which raises it to `">=0.5.0,<0.6"`.

This release has breaking changes, so see "Breaking in v0.5.0" below before you upgrade. The compiler reports most of them. The following raise only when the program runs: `from_string` on a text that is not a matrix, a negative power of an integer matrix, and `lstsq` with dependent columns. An index outside a view now stops the program.

### ⭐️ New in v0.5.0

1. **`norm`** computes the `"2"`, `"-2"` and `"nuc"` norms from `svd`, over floating-point and complex matrices. Before, these orders raised.
1. **`cond`**: the condition number in the 2-norm, the largest singular value over the smallest, over floating-point and complex matrices. A matrix with a zero singular value gives infinity.
1. **`matrix_rank`**: the number of singular values above `tol`, which defaults to NumPy's `S[0] * max(m, n) * eps`, over floating-point and complex matrices. `tol` is keyword-only.
1. **`pinv`**: the Moore-Penrose pseudo-inverse, for a matrix of any shape and rank, over floating-point and complex elements. `rtol` is keyword-only and defaults to `max(m, n) * eps`, the relative threshold of `matrix_rank`, where NumPy's default is `1e-15`.
1. A writable view has the methods of a matrix that write: `set`, `store`, the in-place operators, `view_mut`, `rows_mut` and `cols_mut`, as in `A.view_mut(Slice(0, 2), Slice(0, 2)).set(1.0)`. They do not compile on a read-only view. `sort_inplace` takes a writable view as well as a matrix.
1. Every routine accepts a writable view. Before, about thirty needed `v.as_imm()`.
1. `A[i, :]` and `A[:, j]` give a row or a column as a view, and `A.view_mut(i, cols)` and `A.view_mut(rows, j)` give a writable one. `A.set(i, cols, x)` and `A.set(rows, j, x)` write to one.
1. **`ReadView`** and **`WriteView`** name the arguments of your own functions: `a: la.ReadView[Float64, _]` accepts a matrix and any view, `var target: la.WriteView[Float64, _]` a writable view.
1. **`la.Rational`** (also `la.Frac`), the fractions of Decimo, is an element type. `lu`, `det`, `solve` and `inv` are exact over it.
1. `==` and `!=`, and `+=`, `-=`, `*=` and `/=`, work on `BInt`, `Decimal`, `Dec128` and complex matrices.
1. Every public routine is reached as `la.<name>`, now also `add`, `sub`, `floordiv`, `mod`, `neg`, `matmul` and the six comparisons.
1. The second operand of an element-wise routine can be a number, as in `la.isclose(A, 0.0)`.
1. `sum` along an axis, `zeros_like`, `ones_like` and `full_like` take the element types of Decimo and complex numbers, and `diag` takes a view.
1. `StaticMatrix` has the operator `-`.
1. `to_numpy`, `assert_matrices_equal` and `assert_matrices_close` accept views.

### 🛠 Changed in v0.5.0

1. Linamo is published to [Mojo Forge](https://forge.mojolang.org), starting with v0.4.0. Earlier releases stay on the modular-community channel. Put `https://forge.mojolang.org` at the end of the `channels` list and run `pixi add linamo`. The package holds the source.
1. `sum`, `mean`, `variance`, `stddev`, `cov` and `norm` of a `Float32` or `Float16` matrix add up in `Float64` and round once at the end.
1. `svd` is several times more accurate on large floating-point matrices.
1. Faster than v0.4.0, on `Float64` matrices from about 200 x 200: `inv`, and `solve` with many right-hand sides, more than 4 times, `solve` with one 2 times, `solve_lu` with one 4 to 6 times, `cholesky` 4 to 5 times, `lu` and `det` 2 times, `lstsq` 14 times, `qr` 3.6 times, `svd` 2.8 times, `sum`, `prod`, `min`, `max` and `norm` 6 to 7 times, `mean` 10 times, `variance` 9 times, `cov` 6 times, `reshape` 3 to 4 times, and `argsort` along an axis 2 to 3 times. Indexing a matrix in a loop is about 8 times faster.
1. On matrices of 10 x 10 and smaller, `lu`, `qr`, `argsort` and `cov` can be up to 1.8 times slower than in v0.4.0, and the sums of a `Float32` matrix along an axis 2.4 times. These are differences of less than half a microsecond.
1. `lstsq` no longer builds the full `m x m` Q, so it can solve tall systems that did not fit in memory before.
1. The error for operands of different shapes names both shapes.
1. The in-place operators with a number accept an element of the same matrix, as in `a /= a[0, 0]`. Before, that did not compile.
1. `lu` of a complex matrix chooses the pivot by `|re| + |im|`, as LAPACK does, and not by the magnitude. L, U and P can thus differ from those of v0.4.0. Both are valid.
1. The function that you pass to `apply_along_axis` can take its argument as `la.ReadView[Float64, _]`.
1. Dividing a complex number by zero raises `ZeroDivisionError`, as Decimo does, and not `ValueError`.
1. The error for an index outside a matrix names the index and the size.

### 🛠 Fixed in v0.5.0

1. `det` of a `BInt` matrix was wrong, because its division truncates. For example, it was -6 for `[[1, 2], [3, 4]]`. It is now exact.
1. `svd` returned 0 or an inaccurate value for a singular value smaller than about 1e-154 times the largest (in `float64`), because the squares of the column's entries underflowed. It now returns the value.
1. A view that was used after its matrix was reassigned read freed memory. This is now a compile error, `use of invalidated interior reference`. The same goes for row and column iterators and for references to elements.
1. `det`, `inv`, `solve`, `lu`, `cholesky`, `qr` and `lstsq` gave wrong numbers for an integer matrix, because its division truncates. They no longer compile for one. See "Breaking in v0.5.0" below.
1. The mean of a large `Float32` matrix could be off by more than 1%, and its variance by much more, because the rounding errors of the sum added up.
1. `lstsq` returned very large numbers or NaN when the columns of A are linearly dependent. It now raises `ValueError` and names `pinv`.
1. `from_numpy` and `to_numpy` gave wrong values for `Bool`, the unsigned integers, `Int` and a few other types, and could write past the end of the array for 128-bit integers. A type that NumPy does not have now raises.
1. An index outside a view, such as `w[0, 3]` on a 2 x 2 view, read or wrote an element of the parent matrix. It now stops the program.
1. The constructors of `Matrix` and `MatrixView` check in every build that the shape fits the buffer, so a wrong, negative or overflowing shape stops the program. Before, only a build with `-D ASSERT=all` checked, and other programs could read or write outside the buffer. `broadcast_to` raises on a negative shape.
1. `qr` and `lstsq` were wrong or gave NaN for very small or very large elements, for example below about 1e-23 in `Float32`, or above a few thousand in `Float16`. The entries of R below the diagonal are now exactly zero.
1. The division and magnitude of complex numbers no longer overflow or underflow for very large or very small values.
1. `det` of a floating-point or complex matrix no longer overflows if only a partial product is out of range, and `lu` no longer loses a NaN below a zero pivot.
1. `corrcoef` gave NaN or a wrong number if a variance did not fit in the element type, for example for `Float32` data around 1e20 or ordinary `Float16` data. The same goes for `stddev` of narrow complex elements.
1. `solve` and `inv` of a `Float16` matrix could give infinity although the solution fits.
1. `-A` turned 0.0 into 0.0 and not into -0.0.
1. `empty`, `zeros` and similar routines allocated too little memory for a shape whose size in bytes does not fit in an `Int`. They now stop the program or raise.
1. `svd` of a `Float16` matrix, and `matrix_rank`, `pinv`, `cond` and the norms that use it, could fail to converge or be wrong for small columns.
1. `from_string` left out a missing element, as in `"[[1, , 3]]"`, and merged an element beside a row, or a second matrix, into the result. These now raise.
1. An index outside a `StaticMatrix` gave a wrong element. It now stops the program.
1. A slice with a step of zero gave an empty view. It now raises.
1. `assert_matrices_close` accepted a finite value against an infinity, and integers whose difference wraps around.

### 💔 Breaking in v0.5.0

1. `lu`, `det`, `solve`, `solve_lu`, `inv`, `cholesky`, `qr` and `lstsq` no longer compile for an integer matrix. Convert it first, as in `la.det(a.astype[Float64]())`. `det` still takes `BInt`, while `lu`, `solve`, `solve_lu` and `inv` do not. `astype` is only for Mojo scalars, so copy a `BInt` matrix by element, as in `R[i, j] = la.Rational(A[i, j])` with `R = la.zeros[la.Rational](n, n)`. The result is then exact. A negative `matrix_power` of an integer matrix raises.
1. `/`, `/=` and `div` no longer compile for a matrix of integers or `BInt`, because the quotient was truncated without a word. Write `a // b`, which rounds down instead of toward zero, or convert the matrix first, as in `a.astype[Float64]() / 2.0`. `BInt` has no `//`, so convert it to `la.Rational` as above.
1. The origin of a view is `origin_of(m._data[0])` and no longer `origin_of(m._data)`. A function that returns a view of its argument `m` can be declared with `-> type_of(m.view())`.
1. The element parameter of `Matrix`, `MatrixView` and `StaticMatrix` is called `Element` and no longer `T`. This matters only if it was passed by name. Before, `A.T()` compiled and was the number zero; write `A.transpose()`.
1. `linamo.errors` has only the errors that Linamo raises: `ValueError`, `IndexError` and `ZeroDivisionError`. Import the others from `decimo.errors`.
1. Because the use of a freed view is now an error, a view can no longer be used after its matrix was passed as a `mut` argument, which includes `a += b` with a matrix or view `b`, `set`, `store` and `sort_inplace`, as in `var v = a[:, :]`, `a += b`, `print(v)`. Slice again after the change. `a[i, j] = x`, `a += 1.0` and writes through `a.view_mut(...)` leave earlier views valid.
1. `fill`, `assign`, `store`, `view_mut`, `rows_mut` and `cols_mut` of `linamo.routines.mutation` are removed, and so is the module. Write `v.set(x)` for `fill(v, x)` and `assign(v, x)`, `v.set(rows, cols, x)` for `fill(v, rows, cols, x)`, `v.store[4](i, j, x)` for `store[4](v, i, j, x)`, and `A.rows_mut()` for `rows_mut(A)`.
1. The `scalar_*` routines are removed. Leave out the prefix, as in `la.isclose(A, 0.0)` for `la.scalar_isclose(A, 0.0)`. For `scalar_rsub` and `scalar_rdiv`, write `1.0 - A` and `1.0 / A`.
1. `rows()`, `cols()` and iteration over a writable view give read-only views. Use `rows_mut()` and `cols_mut()` to write.
1. These arguments are keyword-only: `rtol`, `atol` and `equal_nan` of `isclose` and `allclose`, `rtol` and `atol` of `assert_matrices_close`, `rowvar` of `cov` and `corrcoef`, and `endpoint` of `linspace`.
1. The first two arguments of most routines are named `a` and `b`. Some were named `m`, `mat`, `view` or `other`, which matters only if they were passed by name. `view_mut` takes `rows` and `cols`.
1. The trait `MatrixLike`, which nothing used, is removed.
1. `view_mut`, `rows_mut` and `cols_mut` of a read-only matrix no longer compile. Before, they gave a read-only view.
1. A function with an origin parameter, passed to `apply_along_axis`, is written without that argument: `apply_along_axis[1, f]` for `apply_along_axis[1, f[type_of(v).origin]]`. If it has other parameters, write `_` for the origin, as in `f[DType.float64, _]`.
1. `linspace` no longer compiles for an integer element type, which truncated the values. `la.linspace(0, 1, 5)` is one, so write `la.linspace(0.0, 1.0, 5)`.
1. `from_string` no longer takes `;` as a separator.
1. An in-place operator with a scalar and `view_mut` no longer compile on a matrix in a `Dict`, as in `d["x"] += 1.0`. Write `ref m = d["x"]` and then `m += 1.0`.

## 20261224 (v0.4.0)

Linamo v0.4.0 updates the package to **Mojo v1.3.0** and adds `svd`,
statistics, `norm`, `randn`, `solve_lu` and `issymmetric`. On macOS, `matmul`
of floating-point matrices calls Accelerate.

### ⭐️ New in v0.4.0

1. **Statistics:** `mean`, `variance` (`var` is a Mojo keyword and thus cannot be used), `stddev`, `cov` and `corrcoef`, over floating-point, `Decimal`, `Dec128` and complex elements. `cov` and `corrcoef` take the columns as the variables; pass `rowvar=True` for NumPy's layout. `ddof` is keyword-only.
1. **`norm`**: the Frobenius (`"fro"`, the default), `"1"`, `"-1"`, `"inf"` and `"-inf"` matrix norms, over every numeric element type; `"fro"` needs a square root, so not integers or `BInt`. A complex matrix has a real norm. The 2-norm and the nuclear norm need SVD and raise for now.
1. **`randn`**: a floating-point matrix of normally distributed random values, standard normal by default, with optional `mean` and `stddev` of any scalar type. `seed` pins it as it pins `rand`.
1. **`svd`**: the singular value decomposition by one-sided Jacobi, over floating-point and complex elements. It returns `(U, S, Vh)` as `numpy.linalg.svd` does, with `S` a descending `List` of real values. `full_matrices` is keyword-only and defaults to `True`.
1. **`solve_lu`**: solves Ax = b from `lu(A)`, passed as it comes, so one factorisation serves many right-hand sides.
1. **`issymmetric`**: as SciPy's, exact by default or within `atol` / `rtol`. A complex matrix is compared with its plain transpose.

### 🛠 Changed in v0.4.0

1. On macOS, `matmul` of `float32` and `float64` matrices calls Apple's Accelerate (`cblas_sgemm` / `cblas_dgemm`), about 3 to 8 times faster for `float64` and 6 to 15 times for `float32` on large dense matrices, and more on strided views. Results can differ from before in the last bits.
1. `rand`'s `low` and `high` may be of any scalar type, e.g. `Float64` bounds for a `Float32` matrix. Before, they had to be of the element type. For an integer element type, `rand` raises `ValueError` if a bound is not a whole number the type can hold.
1. `Complex.from_string` takes a `StringSpan`, as `Parsable.from_string` does in Decimo 0.17.0. Before, it took a `StringSlice`.
1. Dependencies: Decimo `>=0.17.0,<0.18.0` and MAX `>=26.8.0,<26.9.0`.

### 🛠 Fixed in v0.4.0

1. `matmul` with a column-contiguous left operand (F-order, or an `n x 1` matrix) read and wrote a freed buffer in v0.1.0 and v0.2.0, giving wrong products and corrupting the heap ([#1](https://github.com/mojomath/linamo/issues/1)). v0.3.0 was not affected in practice; the buffer's lifetime is now explicit, and tests cover every layout pair.
1. On a singular floating-point matrix, `solve`, `inv` and a negative `matrix_power` raise `ValueError` instead of returning infinities or NaN, and `lu` and `det` no longer give NaN on a zero column. Floating point now behaves as the other element types already did.
1. NaN follows NumPy's rules: `min` and `max` return NaN, `argmin` and `argmax` return the position of the first NaN, and `sort`, `sort_inplace` and `argsort` put NaNs last. Before, the result depended on where the NaN stood.

### 💔 Breaking in v0.4.0

1. `Complex.Inner` and `Complex.Real` are removed. Write `std.complex.ComplexScalar[d]` and `Scalar[d]` instead.
1. `MatrixAxisIter.__has_next__` is removed. Mojo 1.3 ends a `for` loop when `__next__` raises `StopIteration`, which the iterator now does.
1. Element-wise `pow` of an integer matrix raises `ValueError` on a negative exponent, where Mojo 1.2 gave 0 and Mojo 1.3 aborts. `pow` with a scalar exponent is therefore a raising call.
1. **Linamo requires Mojo v1.3.0.** Use v0.3.0 for Mojo v1.2.0.

## 20261025 (v0.3.0)

Linamo v0.3.0 updates the package to **Mojo v1.2.0**. There are no API
changes.

### 🛠 Changed in v0.3.0

1. Dependencies: Decimo `>=0.16.0,<0.17.0` and MAX `>=26.7.0,<26.8.0`.

### 💔 Breaking in v0.3.0

1. **Linamo requires Mojo v1.2.0.** Use v0.2.0 for Mojo v1.1.0.

## 20261002 (v0.2.0)

Linamo v0.2.0 updates the package to **Mojo v1.1.0** and adds complex
matrices.

### ⭐️ New in v0.2.0

1. **Complex matrices.** `Complex[d]`, with aliases `CFloat64` and `CFloat32`,
   is a matrix element type. `lu`, `det`, `solve`, `inv`, `matrix_power`,
   `cholesky`, `qr` and `lstsq` support it, and `from_string` reads `a+bi`
   literals. It is not `Comparable`, so `sort`, `min` and `max` are absent.
1. **`conj_transpose`**, as a routine and a method, through the new
   `Conjugable` trait. It is the plain transpose for real element types.

### 🛠 Changed in v0.2.0

1. Pivoting in `lu`, `det`, `solve`, `inv` and `matrix_power` ranks by
   magnitude, not by order. Results are unchanged.
1. `Matrix.__init__(nrows, ncols, row_stride, col_stride)` accepts any
   `Numeric` element type.
1. A parameterised element type keeps its parameters in the printed header,
   e.g. `Matrix[Complex[float64]]`.
1. Dependencies: Decimo `>=0.15.0,<0.16.0` and MAX `>=26.6.0,<26.7.0`.

### 💔 Breaking in v0.2.0

1. **Linamo requires Mojo v1.1.0.** Use v0.1.0 for Mojo v1.0.0.
1. `Integer` is no longer re-exported. Use `BInt` (or `BigInt`) instead.

## 20260901 (v0.1.0)

Linamo v0.1.0 is the first release: linear algebra for Mojo, specialised for
two-dimensional matrices. It targets **Mojo v1.0.0** and depends on
**Decimo v0.13.0**, whose `Numeric` and `Parsable` traits are what let a matrix
be parameterised on an element *type* rather than a `DType` — the same
operators and routines run over `Float64` and over arbitrary-precision numbers.
Everything below is new, so this entry is an inventory of the surface rather
than a diff.

### ⭐️ New in v0.1.0

**Types:**

1. **`Matrix[T]`** — an owning, dense 2-D matrix in row- or column-major
   layout. The data buffer is a `List`, not a raw pointer, so the type is
   written in safe Mojo.
1. **`MatrixView[T]`** — a non-owning window over a `Matrix`, with strides, so
   a slice, a row, a column or a transpose costs no copy. Views are
   **read-only by default**; a mutable view exists only through the
   `mutation` module, which is what keeps an accidental write from reaching
   the matrix behind someone else's view.
1. **`StaticMatrix[T, rows, cols]`** — a matrix whose shape is a compile-time
   parameter, so a shape mismatch is a compile error rather than a raise.
   `to_matrix()` crosses over to the dynamic types.
1. The **`MatrixLike`** trait and the row/column iterators are shared by all
   three.

**Element types:**

1. Any Mojo scalar (`Float64`, `Int32`, …), plus `bool_` for the masks that
   comparisons return.
1. Decimo's exact numbers — **`BInt`**, **`Decimal`** (`BigDecimal`) and
   **`Decimal128`** — are re-exported, so `la.matrix[Decimal]` needs no second
   import. Decomposition, `det`, `solve` and `inv` run over them, which makes
   exact elimination available where binary floating point cannot say `0.3`.

**Creation:** `matrix`, `smatrix`, `from_list`, `from_string`, `zeros`,
`ones`, `full`, `empty`, `eye`, `identity`, `diag`, `arange`, `linspace`, the
`*_like` forms, and `rand` / `seed`.

**Operators and math:** `+`, `-` and unary `-` are element-wise; **`*` and `@`
are both the matrix product** and `**` is repeated multiplication
(`A**-1` inverts). The element-wise product, quotient and power have no symbol
left, so they are the `mul`, `div` and `pow` methods and routines. Scalars,
reflected operands and the in-place forms are supported throughout, alongside
`matmul`, `min`, `max`, `prod`, `sum`, `cumsum`, `cumprod`, `argmin`, `argmax`,
`sort`, `argsort` and `sort_inplace`.

**Comparison and logic:** the comparison operators return a `bool_` mask;
`isclose` / `allclose` compare approximately, the `logical_*` family combines
masks, and `all` / `any` reduce one to a verdict. Each has a `scalar_*` form
for a matrix against a single value.

**Shape, layout and mutation:** `reshape`, `reshape_view`, `resize`,
`flatten`, `contiguous`, `reorder_layout`, `broadcast_to` and `astype`. Writes
go through the `mutation` module — `view_mut`, `rows_mut`, `cols_mut`, `fill`,
`assign`, `store` — which is the library's only source of a mutable view.

**Linear algebra:** `transpose`, `trace`, `lu` (PA = LU), `cholesky`, `qr`,
`det`, `solve`, `inv`, `matrix_power` and `lstsq`. `matmul` dispatches over
four SIMD paths according to the contiguity of its operands.

**Custom operations:** `fold` and `apply_along_axis` express a reduction or a
per-row transform that the library does not name itself.

**Interoperability and printing:** `from_numpy` / `to_numpy` round-trip
through NumPy, and every type prints through one aligned grid that shows the
element type, the shape, and the strides when they are not the dense ones.
Large matrices elide rows and columns; long fractions are trimmed and marked.

**Errors:** `linamo.errors` re-exports the six kinds Linamo raises
(`ConversionError`, `IndexError`, `KeyError`, `OverflowError`, `ValueError`,
`ZeroDivisionError`) from `decimo.errors`, keeping `call_location()` pointing
at the Linamo line that raised.

**Documentation, tests and install:**

1. The **[User Manual](MANUAL.md)** is the prose tour — the two types and
   their mutability model first, since that is the part NumPy does not
   prepare you for. The per-symbol reference is in the docstrings and is
   generated with `mojo doc`.
1. **572 tests** across 37 files run under `-D ASSERT=all`, including
   differential tests against NumPy, and four runnable examples cover the
   public API of each type.
1. **`pixi add linamo`** from the
   [modular-community](https://prefix.dev/channels/modular-community/packages/linamo)
   channel brings in Mojo, MAX and Decimo. From a checkout,
   `pixi run test`, `examples` and `pack` need no separate setup step.
