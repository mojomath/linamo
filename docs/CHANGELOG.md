# Linamo changelog

This is a list of changes for the Linamo package.

## Unreleased

### ⭐️ New

1. **`norm`** computes the `"2"`, `"-2"` and `"nuc"` norms from `svd`, over floating-point and complex matrices. Before, these orders raised.
1. **`cond`**: the condition number in the 2-norm, the largest singular value over the smallest, over floating-point and complex matrices. A matrix with a zero singular value gives infinity.
1. **`matrix_rank`**: the number of singular values above `tol`, which defaults to NumPy's `S[0] * max(m, n) * eps`, over floating-point and complex matrices. `tol` is keyword-only.
1. **`pinv`**: the Moore-Penrose pseudo-inverse, for a matrix of any shape and rank, over floating-point and complex elements. `rcond` is keyword-only and defaults to `max(m, n) * eps`, the relative threshold of `matrix_rank`, where NumPy's default is `1e-15`.

### 🛠 Changed

1. Linamo is published to [Mojo Forge](https://forge.mojolang.org), starting with v0.4.0. Earlier releases stay on the modular-community channel. Put `https://forge.mojolang.org` at the end of the `channels` list and run `pixi add linamo`. The package holds the source.
1. `det` of a `BInt` matrix is exact.
1. `sum`, `mean`, `variance`, `stddev`, `cov` and `norm` of a `Float32` or `Float16` matrix add up in `Float64` and round once at the end.
1. `svd` is several times more accurate on large floating-point matrices.
1. The in-place operators with a scalar accept an element of the same matrix, as in `a /= a[0, 0]`. Before, that did not compile.

### 🛠 Fixed

1. `svd` returned 0 for a singular value smaller than about 1e-154 times the largest (in `float64`), because the squares of the column's entries underflowed. It now returns the value.
1. A view that was used after its matrix was reassigned read freed memory. This is now a compile error, `use of invalidated interior reference`. The same goes for row and column iterators and for references to elements.
1. `det`, `inv`, `solve`, `lu`, `cholesky`, `qr` and `lstsq` gave wrong numbers for an integer matrix, because its division truncates. They no longer compile for one. See "Breaking" below.
1. The mean of a large `Float32` matrix could be off by more than 1%, and its variance by much more, because the rounding errors of the sum added up.
1. `lstsq` returned very large numbers or NaN when the columns of A are linearly dependent. It now raises `ValueError` and names `pinv`.
1. `from_numpy` and `to_numpy` gave wrong values for `Bool`, the unsigned integers, `Int` and a few other types, and could write past the end of the array for 128-bit integers. A type that NumPy does not have now raises.
1. An index outside a view, such as `w[0, 3]` on a 2 x 2 view, read or wrote an element of the parent matrix. It now stops the program.
1. The constructors of `Matrix` and `MatrixView` check in every build that the shape fits the buffer, so a wrong, negative or overflowing shape stops the program. Before, only a build with `-D ASSERT=all` checked, and other programs could read or write outside the buffer. `broadcast_to` raises on a negative shape.
1. `qr` and `lstsq` were wrong or gave NaN for very small or very large elements, for example below about 1e-23 in `Float32`. The entries of R below the diagonal are now exactly zero.
1. The division and magnitude of complex numbers no longer overflow or underflow for very large or very small values.
1. `det` of a floating-point or complex matrix no longer overflows if only a partial product is out of range, and `lu` no longer loses a NaN below a zero pivot.
1. `assert_matrices_close` accepted a finite value against an infinity, and integers whose difference wraps around.

### 💔 Breaking

1. `lu`, `det`, `solve`, `solve_lu`, `inv`, `cholesky`, `qr` and `lstsq` no longer compile for an integer matrix. Convert it first, as in `la.det(a.astype[Float64]())`. `det` still takes `BInt`, while `lu`, `solve`, `solve_lu` and `inv` do not. A negative `matrix_power` of an integer matrix raises.
1. Because the use of a freed view is now an error, a view can no longer be used after its matrix was passed as a `mut` argument, which includes `a += b` with a matrix or view `b`, `set`, `store` and `sort_inplace`, as in `var v = a[:, :]`, `a += b`, `print(v)`. Slice again after the change. `a[i, j] = x`, `a += 1.0` and writes through `a.view_mut(...)` leave earlier views valid.
1. For the same reason, assigning to a matrix the result of a non-raising function of its own view no longer compiles, as in `a = a[:, :] * 2.0`. Write `var t = a[:, :] * 2.0` and then `a = t^`. `a[0, 0] = a.unsafe_get(1, 1)` needs a temporary too; `a[0, 0] = a[1, 1]` does not. `a = a * 2.0`, `a = la.transpose(a)` and the other routines exported as `la.<name>` still take the matrix itself. The `scalar_*` routines that are only in `routines.math` and `routines.logic` do not: write `a = a * 2.0` for `a = scalar_mul(a, 2.0)`.
1. An in-place operator with a scalar no longer compiles on a matrix in a `Dict`, as in `d["x"] += 1.0`. Write `ref m = d["x"]` and then `m += 1.0`.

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
