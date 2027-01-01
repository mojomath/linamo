"""
Defines mathematical routines for matrices.
"""

from std.algorithm import vectorize
from std.ffi import OwnedDLHandle
from max.algorithm import parallelize
from std.sys import (
    CompilationTarget,
    num_physical_cores,
)

from decimo import Numeric

from linamo.errors import ValueError
from linamo.types.static_matrix import StaticMatrix
from linamo.types.matrix import Matrix
from linamo.types.matrix_view import MatrixView
from linamo.routines.functional import (
    check_axis,
    check_same_shape,
    fold_axis,
    fold_simd,
    lanes_to_matrix,
)
from linamo.utils.element import check_quotient, native_width
from linamo.utils.indexing import get_offset
from linamo.utils.kernels import add_scaled, dot

# [Mojo Miji]
# The routines below take `MatrixView` operands and nothing else: one signature
# per operation, not one per combination of `Matrix` and `MatrixView`. A
# `Matrix` argument converts implicitly (see the `@implicit` constructor in
# `types/matrix_view.mojo`), so `add(a, b)` compiles whichever of the two types
# each operand happens to be, and the conversion is an O(1) metadata copy.
#
# A trait bound cannot do this job. `def add[M: SomeTrait](a: M, b: M)` fails
# for a reason deeper than the missing parameterised traits: converting `M` to
# a view has to yield a type whose `origin` parameter depends on the *borrow of
# the argument*, and no trait method can name that. An implicit constructor
# can, because `out self` may be written in terms of the argument. Operand-type
# genericity therefore goes through conversion, not through a trait.

# ===---------------------------------------------------------------------- ===#
# StaticMatrix element-wise operations
# ===---------------------------------------------------------------------- ===#
# `StaticMatrix` keeps its own overloads: it holds a single SIMD register
# rather than a strided buffer, so it shares no kernel with the code below.


def add[
    T: Copyable & Deinitable, nrows: Int, ncols: Int, //
](
    a: StaticMatrix[T, nrows, ncols], b: StaticMatrix[T, nrows, ncols]
) -> StaticMatrix[T, nrows, ncols]:
    """Performs element-wise addition of two matrices.

    Args:
        a: The first input matrix.
        b: The second input matrix.

    Returns:
        A new matrix containing the element-wise sum of a and b.
    """
    return StaticMatrix[T, nrows, ncols](a._data + b._data)


def sub[
    T: Copyable & Deinitable, nrows: Int, ncols: Int, //
](
    a: StaticMatrix[T, nrows, ncols], b: StaticMatrix[T, nrows, ncols]
) -> StaticMatrix[T, nrows, ncols]:
    """Performs element-wise subtraction of two matrices.

    Args:
        a: The first input matrix.
        b: The second input matrix.

    Returns:
        A new matrix containing the element-wise difference of a and b.
    """
    return StaticMatrix[T, nrows, ncols](a._data - b._data)


def mul[
    T: Copyable & Deinitable, nrows: Int, ncols: Int, //
](
    a: StaticMatrix[T, nrows, ncols], b: StaticMatrix[T, nrows, ncols]
) -> StaticMatrix[T, nrows, ncols]:
    """Performs element-wise multiplication of two matrices.

    Args:
        a: The first input matrix.
        b: The second input matrix.

    Returns:
        A new matrix containing the element-wise product of a and b.
    """
    return StaticMatrix[T, nrows, ncols](a._data * b._data)


def div[
    T: Copyable & Deinitable, nrows: Int, ncols: Int, //
](
    a: StaticMatrix[T, nrows, ncols], b: StaticMatrix[T, nrows, ncols]
) -> StaticMatrix[T, nrows, ncols]:
    """Performs element-wise division of two matrices.

    Args:
        a: The first input matrix.
        b: The second input matrix.

    Returns:
        A new matrix containing the element-wise quotient of a and b.
    """
    check_quotient[T]()
    return StaticMatrix[T, nrows, ncols](a._data / b._data)


def matmul[
    T: Copyable & Deinitable, nrows: Int, ncols: Int, inner_dim: Int, //
](
    a: StaticMatrix[T, nrows, inner_dim],
    b: StaticMatrix[T, inner_dim, ncols],
) -> StaticMatrix[T, nrows, ncols]:
    """Performs matrix multiplication of two matrices.

    Args:
        a: The first input matrix.
        b: The second input matrix.

    Returns:
        A new matrix containing the product of a and b.
    """
    comptime d = StaticMatrix[T, nrows, ncols].dtype
    var result = StaticMatrix[T, nrows, ncols]()
    for i in range(nrows):
        for j in range(ncols):
            var sum = Scalar[d](0)
            for k in range(inner_dim):
                sum += rebind[Scalar[d]](a[i, k]) * rebind[Scalar[d]](b[k, j])
            result._set_flat(i * result.BUFFER_COL_LEN + j, rebind[T](sum))
    return result^


# --------------------------------------------------------------------------- #
# Core view-based matmul implementation
# --------------------------------------------------------------------------- #
# The canonical SIMD-optimised matmul operates on MatrixView.
# Converting Matrix → MatrixView via `.view()` is free (metadata copy only;
# the underlying data lives in a Span that borrows from the Matrix's List).
# This avoids duplicating the implementation for every Matrix/View combination.


# Rows (or columns) a worker must own before spawning it pays for itself.
comptime _MATMUL_ITEMS_PER_WORKER = 24


def _check_inner_dimensions(a: MatrixView, b: MatrixView) raises:
    """Raises unless `a @ b` is defined."""
    if a.ncols() != b.nrows():
        raise ValueError(
            function="matmul()",
            message=String(
                "Cannot multiply a ",
                a.nrows(),
                "x",
                a.ncols(),
                " matrix by a ",
                b.nrows(),
                "x",
                b.ncols(),
                (
                    " one: the columns of the first and the rows of the second"
                    " must match."
                ),
            ),
        )


def _matmul_workers(items: Int) -> Int:
    """Worker count for splitting `items` rows (or columns) across cores.

    Returns 0 or 1 when the work is too small to be worth dispatching, which
    the caller reads as "run this loop serially".

    Args:
        items: The number of rows or columns the parallel loop ranges over.

    Returns:
        The number of workers to hand to `parallelize`.
    """
    # One task per row asks the scheduler to dispatch work items far smaller
    # than the dispatch itself; chunking amortises that. The cap sits below the
    # core count because a barrier-synchronised loop finishes no sooner than
    # its slowest worker, and the slowest core on an asymmetric machine is much
    # slower than the rest.
    var cap = num_physical_cores() * 3 // 4
    if cap < 1:
        cap = 1
    var workers = items // _MATMUL_ITEMS_PER_WORKER
    if workers > cap:
        workers = cap
    return workers


def _for_each[F: def(Int) -> None, //](body: F, n: Int):
    """Calls `body(i)` for `i` from 0 to `n - 1`, in parallel if it pays."""
    var workers = _matmul_workers(n)
    if workers > 1:
        parallelize(body, n, workers)
    else:
        for i in range(n):
            body(i)


# --------------------------------------------------------------------------- #
# Apple Accelerate (macOS, float32 and float64)
# --------------------------------------------------------------------------- #
# On macOS, float32 and float64 products go to `cblas_sgemm` / `cblas_dgemm` in
# Apple's Accelerate framework, which ships with every macOS and reaches the
# matrix hardware of Apple silicon that SIMD code cannot. On other systems and
# for other element types, the `comptime if` in `_matmul_view_simd` drops this
# path at compile time.
#
# The library is opened on every call. `dlopen` of a loaded library is cheap
# when it is given the library's install name; what costs microseconds is
# `dlsym` through the umbrella framework, which only re-exports the symbol, so
# the framework path is the second choice.

comptime _LIBBLAS_PATH = (
    "/System/Library/Frameworks/Accelerate.framework/Versions/A/Frameworks"
    "/vecLib.framework/Versions/A/libBLAS.dylib"
)
"""Install name of Accelerate's BLAS library: the fast one to open."""

comptime _ACCELERATE_PATH = (
    "/System/Library/Frameworks/Accelerate.framework/Accelerate"
)
"""The umbrella framework, in case the install name ever moves."""

comptime _CBLAS_ROW_MAJOR = Int32(101)
comptime _CBLAS_NO_TRANS = Int32(111)
comptime _CBLAS_TRANS = Int32(112)

comptime _ACCELERATE_MIN_WORK = 14 * 14 * 14
"""`M * N * K` below which the call costs more than the arithmetic."""


def _uses_accelerate[dtype: DType]() -> Bool:
    """Whether float `dtype` products go to Accelerate on this target."""
    return CompilationTarget.is_macos() and dtype in (
        DType.float32,
        DType.float64,
    )


def _blas_operand(
    row_stride: Int, col_stride: Int, nrows: Int, ncols: Int
) -> Tuple[Bool, Int32, Int32]:
    """Describes one operand to row-major CBLAS.

    Returns whether BLAS can read the operand in place, its transpose flag and
    its leading dimension. Rows that are contiguous are read as they are;
    contiguous columns are read as the rows of the transpose.
    """
    comptime int32_max = Int(Int32.max)
    if col_stride == 1 and ncols <= row_stride <= int32_max and row_stride > 0:
        return (True, _CBLAS_NO_TRANS, Int32(row_stride))
    if row_stride == 1 and nrows <= col_stride <= int32_max and col_stride > 0:
        return (True, _CBLAS_TRANS, Int32(col_stride))
    return (False, Int32(0), Int32(0))


def _open_blas() raises -> OwnedDLHandle:
    """Opens Accelerate's BLAS, by install name first."""
    try:
        return OwnedDLHandle(_LIBBLAS_PATH)
    except:
        return OwnedDLHandle(_ACCELERATE_PATH)


def _dense_rows[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _]) -> List[Scalar[dtype]]:
    """Copies `a` into a new row-major buffer with no padding."""
    var out = List[Scalar[dtype]](capacity=a.nrows() * a.ncols())
    for i in range(a.nrows()):
        for j in range(a.ncols()):
            out.append(a[i, j])
    return out^


def _matmul_accelerate[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
    mut result: Matrix[Scalar[dtype]],
) -> Bool:
    """Writes `a @ b` into the C-contiguous `result` through Accelerate.

    BLAS reads an operand in place when its rows or its columns are
    contiguous. Any other operand (a strided or broadcast view) is copied into
    a dense buffer first: the copy is O(n^2) against the product's O(n^3), and
    BLAS on the copy is far faster than Linamo's general loop on the view.

    Returns False, leaving `result` untouched, when the product is too small
    to be worth the call or the library cannot be loaded; the caller then runs
    its own kernel.
    """
    comptime gemm_name = (
        "cblas_dgemm" if dtype == DType.float64 else "cblas_sgemm"
    )
    comptime int32_max = Int(Int32.max)
    var M = a.nrows()
    var N = b.ncols()
    var K = a.ncols()
    if M * N * K < _ACCELERATE_MIN_WORK:
        return False
    if M > int32_max or N > int32_max or K > int32_max:
        return False

    var op_a = _blas_operand(a.row_stride(), a.col_stride(), M, K)
    var op_b = _blas_operand(b.row_stride(), b.col_stride(), K, N)
    comptime Ptr = Pointer[Scalar[dtype], ImmAnyOrigin]
    var a_ptr = rebind[Ptr](a._data.unsafe_ptr().unsafe_offset(a.offset()))
    var b_ptr = rebind[Ptr](b._data.unsafe_ptr().unsafe_offset(b.offset()))
    # Stay empty unless an operand has to be copied. They must outlive the
    # call, which the `_ = ...^` lines below make explicit (see issue #1).
    var a_copy = List[Scalar[dtype]]()
    var b_copy = List[Scalar[dtype]]()
    if not op_a[0]:
        a_copy = _dense_rows(a)
        a_ptr = rebind[Ptr](a_copy.unsafe_ptr())
        op_a = (True, _CBLAS_NO_TRANS, Int32(K))
    if not op_b[0]:
        b_copy = _dense_rows(b)
        b_ptr = rebind[Ptr](b_copy.unsafe_ptr())
        op_b = (True, _CBLAS_NO_TRANS, Int32(N))

    var done = True
    try:
        var lib = _open_blas()
        var gemm = lib.get_function(gemm_name)
        gemm(
            _CBLAS_ROW_MAJOR,
            op_a[1],
            op_b[1],
            Int32(M),
            Int32(N),
            Int32(K),
            Scalar[dtype](1),
            a_ptr,
            op_a[2],
            b_ptr,
            op_b[2],
            Scalar[dtype](0),
            result._data.unsafe_ptr(),
            Int32(N),
        )
    except:
        done = False
    _ = a_copy^
    _ = b_copy^
    return done


def _matmul_view_simd[
    dtype: DType, //, use_blas: Bool = True
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
) raises -> Matrix[Scalar[dtype]]:
    """Core matrix multiplication on MatrixView operands.

    On macOS, float32 and float64 products go to Accelerate (see
    `_matmul_accelerate`). Everything else dispatches to one of four
    SIMD-optimised paths based on the memory layout
    of the two operands, falling back to a general stride-aware loop when
    neither operand has contiguous rows or columns. `use_blas=False` skips
    Accelerate, so that tests reach the paths below on macOS too.

    **Path 1 - B row-contiguous** (covers R×R, F×R, any×R):
        Vectorize across B's row (SIMD load), parallelize over A's rows.
        A is accessed element-wise with the generic offset formula.

    **Path 2 - C×F** (A row-contiguous, B column-contiguous):
        Each result element is a dot-product of a contiguous A-row and a
        contiguous B-column.  SIMD vectorize the K loop with `reduce_add`.

    **Path 3 - A column-contiguous** (covers F×F, F×weird):
        Vectorize across A's column (SIMD load), accumulate in a temporary
        contiguous column buffer, then scatter to the C-contiguous result.
        Parallelize over B's columns.

    **Path 4 - General fallback**:
        Stride-aware scalar triple loop, parallelize over rows.

    The result is always a freshly allocated, C-contiguous Matrix.
    """

    _check_inner_dimensions(a, b)

    var M = a.nrows()
    var N = b.ncols()
    var K = a.ncols()

    # Result is always C-contiguous (row-major).
    var result = Matrix[Scalar[dtype]](M, N, N, 1)

    # A matrix times a vector: one dot product for each row of A. Accelerate is
    # faster only for a large matrix.
    comptime blas = use_blas and _uses_accelerate[dtype]()
    if (
        N == 1
        and (not blas or M * K < 8192)
        and a.is_row_contiguous()
        and b.is_col_contiguous()
    ):
        for i in range(M):
            result._data[i] = dot(
                a._data.unsafe_ptr().unsafe_offset(
                    a.offset() + i * a.row_stride()
                ),
                b._data.unsafe_ptr().unsafe_offset(b.offset()),
                K,
            )
        return result^

    comptime if blas:
        if _matmul_accelerate(a, b, result):
            return result^

    # Shared pointer setup – used by all SIMD paths.
    var a_ptr = a._data.unsafe_ptr()
    var b_ptr = b._data.unsafe_ptr()
    var a_off = a.offset()
    var b_off = b.offset()
    var a_rs = a.row_stride()
    var a_cs = a.col_stride()
    var b_rs = b.row_stride()
    var b_cs = b.col_stride()

    # ---------------------------------------------------------------------- #
    # Path 1: B row-contiguous (col_stride == 1)
    # Covers R×R, F×R, and any layout where B's rows are contiguous.
    # Vectorize over B's columns + parallelize over A's rows.
    # ---------------------------------------------------------------------- #
    if b.is_row_contiguous():

        def process_row_broadcast(
            i: Int,
        ) {
            mut result,
            imm a_ptr,
            imm b_ptr,
            imm a_off,
            imm b_off,
            imm a_rs,
            imm a_cs,
            imm b_rs,
            imm N,
            imm K,
        }:
            for k in range(K):
                # Add A[i, k] times row k of B to row i of the result.
                add_scaled(
                    result._data.unsafe_ptr().unsafe_offset(i * N),
                    a_ptr.unsafe_load(a_off + i * a_rs + k * a_cs),
                    b_ptr.unsafe_offset(b_off + k * b_rs),
                    N,
                )

        _for_each(process_row_broadcast, M)

    # ---------------------------------------------------------------------- #
    # Path 2: A row-contiguous, B column-contiguous  (C × F)
    # Both A's row and B's column are contiguous over the K dimension,
    # so each result element is a SIMD dot-product with reduce_add.
    # ---------------------------------------------------------------------- #
    elif a.is_row_contiguous() and b.is_col_contiguous():

        def process_row_dot(
            i: Int,
        ) {
            mut result,
            imm a_ptr,
            imm b_ptr,
            imm a_off,
            imm b_off,
            imm a_rs,
            imm b_cs,
            imm N,
            imm K,
        }:
            for j in range(N):
                result._data[i * N + j] = dot(
                    a_ptr.unsafe_offset(a_off + i * a_rs),
                    b_ptr.unsafe_offset(b_off + j * b_cs),
                    K,
                )

        _for_each(process_row_dot, M)

    # ---------------------------------------------------------------------- #
    # Path 3: A column-contiguous  (covers F × F, F × weird)
    # A's columns are contiguous → vectorize over rows of A.
    # Accumulate in a temporary contiguous column buffer, then scatter to
    # the C-contiguous result.  Parallelize over B's columns.
    # ---------------------------------------------------------------------- #
    elif a.is_col_contiguous():

        def process_col_accumulate(
            j: Int,
        ) {
            mut result,
            imm a_ptr,
            imm b_ptr,
            imm a_off,
            imm b_off,
            imm a_cs,
            imm b_rs,
            imm b_cs,
            imm M,
            imm N,
            imm K,
        }:
            # Temporary column buffer for SIMD accumulation.
            var temp = List[Scalar[dtype]](length=M, fill=0)
            var temp_ptr = temp.unsafe_ptr()

            for k in range(K):
                var b_kj = b_ptr.unsafe_load[width=1](
                    b_off + k * b_rs + j * b_cs
                )

                add_scaled(
                    temp_ptr, b_kj, a_ptr.unsafe_offset(a_off + k * a_cs), M
                )

            # Scatter temp column into result's column j.
            for i in range(M):
                result._data.unsafe_ptr().unsafe_store[width=1](
                    i * N + j, temp_ptr.unsafe_load[width=1](i)
                )

            # [Mojo Miji]
            # `temp` is never named after `temp_ptr` is taken, and Mojo destroys
            # a value after its last use, not at the end of its scope. This is
            # called the ASAP destruction policy. Up to linamo v0.2.0 the
            # pointer was the raw `temp._data`, so `temp` was freed at once and
            # both loops above wrote into freed memory: products that grew from
            # call to call, and a corrupted heap (issue #1). From linamo v0.3.0,
            # `unsafe_ptr()` ties the pointer to `temp`'s origin, which happens
            # to keep it alive; this line says so rather than relying on it.
            _ = temp^

        _for_each(process_col_accumulate, N)

    # ---------------------------------------------------------------------- #
    # Path 4: General fallback – any memory layout
    # ---------------------------------------------------------------------- #
    else:

        def process_row_general(
            i: Int,
        ) {
            mut result,
            imm a,
            imm b,
            imm a_off,
            imm b_off,
            imm a_rs,
            imm a_cs,
            imm b_rs,
            imm b_cs,
            imm N,
            imm K,
        }:
            for j in range(N):
                var sum: Scalar[dtype] = 0
                for k in range(K):
                    sum += (
                        a._data[a_off + i * a_rs + k * a_cs]
                        * b._data[b_off + k * b_rs + j * b_cs]
                    )
                result._data.unsafe_ptr().unsafe_store[width=1](i * N + j, sum)

        _for_each(process_row_general, M)

    return result^


# --------------------------------------------------------------------------- #
# Public matmul entry point
# --------------------------------------------------------------------------- #


def matmul[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
) raises -> Matrix[Scalar[dtype]]:
    """Performs matrix multiplication.

    Either operand may be a `Matrix` or a `MatrixView`; a `Matrix` is converted
    to a read-only view implicitly.

    Args:
        a: The first operand.
        b: The second operand.

    Returns:
        A new C-contiguous matrix containing the product of a and b.
    """
    comptime assert (
        dtype != DType.bool
    ), "`matmul` does not take masks. Convert them first with `astype`."
    return _matmul_view_simd(a, b)


# ===---------------------------------------------------------------------- ===#
# Element-wise operation primitives
# ===---------------------------------------------------------------------- ===#
# [Mojo Miji]
# We define a single, generic `_elementwise_view` function that takes a
# `func: def(Scalar, Scalar) thin -> Scalar` compile-time parameter. This avoids
# duplicating near-identical code for add, sub, mul, div. Each public function
# is a thin wrapper that plugs in the right SIMD dunder method directly
# (e.g. `Scalar[dtype].__add__`).
#
# For C-contiguous operands, a SIMD-vectorised fast path is used (SIMD
# loads/stores with per-lane func application).  For non-contiguous views the
# fallback is a stride-aware double loop.
#
# Every public binary operation takes two `MatrixView` operands and nothing
# else. A `Matrix` argument still works, because `MatrixView` has an
# `@implicit` constructor from `Matrix` (see `types/matrix_view.mojo`), so the
# compiler inserts the conversion at the call site. That is what lets one
# signature stand in for the four combinations of Matrix / MatrixView that used
# to be written out by hand.
#
# The conversion always produces a *read-only* view, which is what makes
# `add(a, a)` legal: two immutable borrows of one matrix are fine, two mutable
# ones are not.
#
# The same pattern is applied to scalar–matrix operations via
# `_scalar_elementwise_view`.

# --------------------------------------------------------------------------- #
# Core view-based element-wise implementation
# --------------------------------------------------------------------------- #


def _elementwise_view[
    dtype: DType,
    out: DType,
    //,
    func: def(Scalar[dtype], Scalar[dtype]) thin -> Scalar[out],
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
) raises -> Matrix[Scalar[out]]:
    """Core element-wise binary operation on two MatrixView operands.

    When both operands are C-contiguous, a SIMD-vectorised fast path is
    taken (linear memory traversal with vectorize).  Otherwise, a stride-aware
    double loop is used.

    The result is always a freshly allocated, C-contiguous Matrix.
    """
    check_same_shape(a, b)
    var M = a.nrows()
    var N = a.ncols()
    var total = M * N
    var result = Matrix[Scalar[out]](M, N, N, 1)

    if a.is_c_contiguous() and b.is_c_contiguous():
        # Fast SIMD path: both operands are dense row-major, so we can do a
        # single linear pass with vectorized loads/stores.
        comptime simd_w = (8 if out == DType.bool else 1) * native_width[
            dtype
        ]()
        var a_ptr = a._data.unsafe_ptr()
        var b_ptr = b._data.unsafe_ptr()
        var a_off = a.offset()
        var b_off = b.offset()

        def vec_op[
            w: Int
        ](idx: Int) {mut result, imm a_ptr, imm b_ptr, imm a_off, imm b_off,}:
            var a_chunk = a_ptr.unsafe_load[width=w](a_off + idx)
            var b_chunk = b_ptr.unsafe_load[width=w](b_off + idx)
            var res = SIMD[out, w]()

            comptime for lane in range(w):
                res[lane] = func(a_chunk[lane], b_chunk[lane])
            result._data.unsafe_ptr().unsafe_store[width=w](idx, res)

        vectorize[simd_w](total, vec_op)
    else:
        # General stride-aware fallback.
        for i in range(M):
            for j in range(N):
                result._data[i * N + j] = func(a[i, j], b[i, j])

    return result^


# --------------------------------------------------------------------------- #
# Core view-based scalar element-wise implementation
# --------------------------------------------------------------------------- #


def _scalar_elementwise_view[
    dtype: DType,
    out: DType,
    //,
    func: def(Scalar[dtype], Scalar[dtype]) thin -> Scalar[out],
](a: MatrixView[Scalar[dtype], _], b: Scalar[dtype]) -> Matrix[Scalar[out]]:
    """Core scalar–matrix element-wise operation on a MatrixView operand.

    When the operand is C-contiguous, a SIMD-vectorised fast path is taken.
    Otherwise, a stride-aware double loop is used.

    The result is always a freshly allocated, C-contiguous Matrix.
    """
    var M = a.nrows()
    var N = a.ncols()
    var total = M * N
    var result = Matrix[Scalar[out]](M, N, N, 1)

    if a.is_c_contiguous():
        comptime simd_w = (8 if out == DType.bool else 1) * native_width[
            dtype
        ]()
        var m_ptr = a._data.unsafe_ptr()
        var m_off = a.offset()

        def vec_scalar[
            w: Int
        ](idx: Int) {mut result, imm m_ptr, imm m_off, imm b,}:
            var m_chunk = m_ptr.unsafe_load[width=w](m_off + idx)
            var s_chunk = SIMD[dtype, w](b)
            var res = SIMD[out, w]()

            comptime for lane in range(w):
                res[lane] = func(m_chunk[lane], s_chunk[lane])
            result._data.unsafe_ptr().unsafe_store[width=w](idx, res)

        vectorize[simd_w](total, vec_scalar)
    else:
        for i in range(M):
            for j in range(N):
                result._data[i * N + j] = func(a[i, j], b)

    return result^


# ===---------------------------------------------------------------------- ===#
# Dynamic element-wise operations: add, sub, mul, div
# ===---------------------------------------------------------------------- ===#
# One signature each. `Matrix` operands convert implicitly, so all four
# combinations of Matrix / MatrixView call straight through to
# `_elementwise_view` with the appropriate SIMD dunder as the kernel.


# --------------------------------------------------------------------------- #
# add
# --------------------------------------------------------------------------- #


def add[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
) raises -> Matrix[Scalar[dtype]]:
    """Element-wise addition of two matrices or views.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, of the same shape.

    Returns:
        A new matrix with `a + b` for every element.

    Raises:
        ValueError: If the shapes differ.
    """
    return _elementwise_view[func=Scalar[dtype].__add__](a, b)


# --------------------------------------------------------------------------- #
# sub
# --------------------------------------------------------------------------- #


def sub[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
) raises -> Matrix[Scalar[dtype]]:
    """Element-wise subtraction of two matrices or views.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, of the same shape.

    Returns:
        A new matrix with `a - b` for every element.

    Raises:
        ValueError: If the shapes differ.
    """
    return _elementwise_view[func=Scalar[dtype].__sub__](a, b)


# --------------------------------------------------------------------------- #
# mul
# --------------------------------------------------------------------------- #


def mul[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
) raises -> Matrix[Scalar[dtype]]:
    """Element-wise multiplication of two matrices or views.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, of the same shape.

    Returns:
        A new matrix with `a * b` for every element.

    Raises:
        ValueError: If the shapes differ.
    """
    return _elementwise_view[func=Scalar[dtype].__mul__](a, b)


# --------------------------------------------------------------------------- #
# div
# --------------------------------------------------------------------------- #


def div[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
) raises -> Matrix[Scalar[dtype]]:
    """Element-wise division of two matrices or views.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, of the same shape.

    Returns:
        A new matrix with `a / b` for every element.

    Raises:
        ValueError: If the shapes differ.
    """
    check_quotient[Scalar[dtype]]()
    return _elementwise_view[func=Scalar[dtype].__truediv__](a, b)


# ===---------------------------------------------------------------------- ===#
# Scalar–Matrix operations
# ===---------------------------------------------------------------------- ===#
# One signature each; a `Matrix` operand converts implicitly.


def add[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _], b: Scalar[dtype]) raises Never -> Matrix[
    Scalar[dtype]
]:
    """Adds a scalar to every element of a matrix or view.

    Args:
        a: The matrix or view.
        b: The number to combine with every element.

    Returns:
        A new matrix with `a + b` for every element.
    """
    return _scalar_elementwise_view[func=Scalar[dtype].__add__](a, b)


def sub[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _], b: Scalar[dtype]) raises Never -> Matrix[
    Scalar[dtype]
]:
    """Subtracts a scalar from every element of a matrix or view.

    Args:
        a: The matrix or view.
        b: The number to combine with every element.

    Returns:
        A new matrix with `a - b` for every element.
    """
    return _scalar_elementwise_view[func=Scalar[dtype].__sub__](a, b)


def mul[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _], b: Scalar[dtype]) raises Never -> Matrix[
    Scalar[dtype]
]:
    """Multiplies every element of a matrix view by a scalar.

    Args:
        a: The matrix or view.
        b: The number to combine with every element.

    Returns:
        A new matrix with `a * b` for every element.
    """
    return _scalar_elementwise_view[func=Scalar[dtype].__mul__](a, b)


def div[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _], b: Scalar[dtype]) raises Never -> Matrix[
    Scalar[dtype]
]:
    """Divides every element of a matrix view by a scalar.

    Args:
        a: The matrix or view.
        b: The number to combine with every element.

    Returns:
        A new matrix with `a / b` for every element.
    """
    check_quotient[Scalar[dtype]]()
    return _scalar_elementwise_view[func=Scalar[dtype].__truediv__](a, b)


# ===---------------------------------------------------------------------- ===#
# Core in-place element-wise implementations
# ===---------------------------------------------------------------------- ===#
# The out-of-place cores above always allocate a fresh C-contiguous result.
# The in-place operators (`+=`, `-=`, ...) must not: they write back through
# the left operand's own strides, so a matrix that is a transpose or a
# non-contiguous buffer stays exactly where it is.


def _elementwise_inplace[
    dtype: DType,
    origin: Origin,
    //,
    func: def(Scalar[dtype], Scalar[dtype]) thin -> Scalar[dtype],
](
    a: MatrixView[Scalar[dtype], origin], b: MatrixView[Scalar[dtype], _]
) raises where origin.mut:
    """Applies `a[i, j] = func(a[i, j], b[i, j])` to every element.

    The operands may not overlap, which the borrow checker ensures: `a` borrows
    its buffer exclusively. With both C-contiguous, a SIMD path is taken.
    """
    check_same_shape(a, b)
    var M = a.nrows()
    var N = a.ncols()
    var a_ptr = a._mut_ptr()

    if a.is_c_contiguous() and b.is_c_contiguous():
        comptime simd_w = native_width[dtype]()
        var b_ptr = b._data.unsafe_ptr()
        var b_off = b.offset()

        def vec_op[w: Int](idx: Int) {imm a_ptr, imm b_ptr, imm b_off}:
            var a_chunk = a_ptr.unsafe_load[width=w](idx)
            var b_chunk = b_ptr.unsafe_load[width=w](b_off + idx)
            var res = SIMD[dtype, w](0)

            comptime for lane in range(w):
                res[lane] = func(a_chunk[lane], b_chunk[lane])
            a_ptr.unsafe_store[width=w](idx, res)

        vectorize[simd_w](M * N, vec_op)
    else:
        for i in range(M):
            for j in range(N):
                var idx = get_offset(i, j, a.row_stride(), a.col_stride())
                a_ptr.unsafe_offset(idx)[] = func(
                    a_ptr.unsafe_offset(idx)[], b[i, j]
                )


def _scalar_elementwise_inplace[
    dtype: DType,
    origin: Origin,
    //,
    func: def(Scalar[dtype], Scalar[dtype]) thin -> Scalar[dtype],
](a: MatrixView[Scalar[dtype], origin], b: Scalar[dtype]) where origin.mut:
    """Applies `a[i, j] = func(a[i, j], scalar)` to every element."""
    var M = a.nrows()
    var N = a.ncols()
    var a_ptr = a._mut_ptr()

    if a.is_c_contiguous():
        comptime simd_w = native_width[dtype]()

        def vec_scalar[w: Int](idx: Int) {imm a_ptr, imm b}:
            var chunk = a_ptr.unsafe_load[width=w](idx)
            var res = SIMD[dtype, w](0)

            comptime for lane in range(w):
                res[lane] = func(chunk[lane], b)
            a_ptr.unsafe_store[width=w](idx, res)

        vectorize[simd_w](M * N, vec_scalar)
    else:
        for i in range(M):
            for j in range(N):
                var idx = get_offset(i, j, a.row_stride(), a.col_stride())
                a_ptr.unsafe_offset(idx)[] = func(a_ptr.unsafe_offset(idx)[], b)


# ===---------------------------------------------------------------------- ===#
# Reflected scalar operand order
# ===---------------------------------------------------------------------- ===#
# `_scalar_elementwise_view` always calls `func(element, scalar)`. For the
# non-commutative reflected operators (`2.0 - A`, `2.0 / A`) the operands have
# to arrive the other way round, so the order is flipped in the kernel rather
# than by threading a `reverse` flag through the core.


def _rsub_op[dtype: DType](a: Scalar[dtype], b: Scalar[dtype]) -> Scalar[dtype]:
    """Returns `b - a`, the operand order `__rsub__` needs."""
    return b - a


def _neg_op[dtype: DType](a: Scalar[dtype], b: Scalar[dtype]) -> Scalar[dtype]:
    """Returns `-a`. `0 - a` would lose the sign of zero."""
    return -a


def _rdiv_op[dtype: DType](a: Scalar[dtype], b: Scalar[dtype]) -> Scalar[dtype]:
    """Returns `b / a`, the operand order `__rtruediv__` needs."""
    return b / a


def neg[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _]) raises Never -> Matrix[Scalar[dtype]]:
    """Negates every element of a matrix or view.

    Args:
        a: The matrix or view.

    Returns:
        A new matrix with `-a` for every element.
    """
    return _scalar_elementwise_view[func=_neg_op[dtype]](a, 0)


# ===---------------------------------------------------------------------- ===#
# Element-wise floordiv, mod, pow
# ===---------------------------------------------------------------------- ===#


# --------------------------------------------------------------------------- #
# floordiv
# --------------------------------------------------------------------------- #


def floordiv[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
) raises -> Matrix[Scalar[dtype]]:
    """Element-wise floor division of two matrices or views.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, of the same shape.

    Returns:
        A new matrix with `a // b` for every element.

    Raises:
        ValueError: If the shapes differ.
    """
    return _elementwise_view[func=Scalar[dtype].__floordiv__](a, b)


# --------------------------------------------------------------------------- #
# mod
# --------------------------------------------------------------------------- #


def mod[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
) raises -> Matrix[Scalar[dtype]]:
    """Element-wise modulo of two matrices or views.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, of the same shape.

    Returns:
        A new matrix with `a % b` for every element.

    Raises:
        ValueError: If the shapes differ.
    """
    return _elementwise_view[func=Scalar[dtype].__mod__](a, b)


# --------------------------------------------------------------------------- #
# pow
# --------------------------------------------------------------------------- #
# An integer raised to a negative power has no integer value. Mojo aborts the
# process on it (since 1.3; before, it returned 0), and an abort cannot be
# caught, so the exponents of an integer matrix are checked first and a
# negative one raises. Floating-point powers need no check.


def _raise_negative_integer_power(function: String) raises:
    """Raises the error for an integer raised to a negative power."""
    raise ValueError(
        function=function,
        message=(
            "An integer matrix cannot be raised to a negative power. Convert"
            " it with `astype` to a floating-point type first."
        ),
    )


def pow[
    dtype: DType, //
](
    a: MatrixView[Scalar[dtype], _],
    b: MatrixView[Scalar[dtype], _],
) raises -> Matrix[Scalar[dtype]]:
    """Element-wise exponentiation of two matrices or views.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, of the same shape.

    Returns:
        A new matrix with `a ** b` for every element.

    Raises:
        ValueError: If the shapes differ, or if the element type is an integer
            and an exponent is negative.
    """
    comptime if dtype.is_integral() and dtype.is_signed():
        for i in range(b.nrows()):
            for j in range(b.ncols()):
                if b[i, j] < 0:
                    _raise_negative_integer_power("pow()")
    return _elementwise_view[func=Scalar[dtype].__pow__](a, b)


# ===---------------------------------------------------------------------- ===#
# Scalar–Matrix operations: floordiv, mod, pow, and reflected sub / div
# ===---------------------------------------------------------------------- ===#
# One signature each; a `Matrix` operand converts implicitly.


def floordiv[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _], b: Scalar[dtype]) raises Never -> Matrix[
    Scalar[dtype]
]:
    """Floor-divides every element of a matrix view by a scalar.

    Args:
        a: The matrix or view.
        b: The number to combine with every element.

    Returns:
        A new matrix with `a // b` for every element.
    """
    return _scalar_elementwise_view[func=Scalar[dtype].__floordiv__](a, b)


def mod[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _], b: Scalar[dtype]) raises Never -> Matrix[
    Scalar[dtype]
]:
    """Takes every element of a matrix view modulo a scalar.

    Args:
        a: The matrix or view.
        b: The number to combine with every element.

    Returns:
        A new matrix with `a % b` for every element.
    """
    return _scalar_elementwise_view[func=Scalar[dtype].__mod__](a, b)


def pow[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _], b: Scalar[dtype]) raises -> Matrix[
    Scalar[dtype]
]:
    """Raises every element of a matrix view to a scalar power.

    Args:
        a: The matrix or view.
        b: The number to combine with every element.

    Returns:
        A new matrix with `a ** b` for every element.

    Raises:
        ValueError: If the element type is an integer and the power is
            negative.
    """
    comptime if dtype.is_integral() and dtype.is_signed():
        if b < 0:
            _raise_negative_integer_power("pow()")
    if b == 2:
        return mul(a.as_imm(), a.as_imm())
    return _scalar_elementwise_view[func=Scalar[dtype].__pow__](a, b)


def _rsub[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _], b: Scalar[dtype]) raises Never -> Matrix[
    Scalar[dtype]
]:
    """Subtracts every element of a matrix view from a scalar (`b - a`)."""
    return _scalar_elementwise_view[func=_rsub_op[dtype]](a, b)


def _rdiv[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _], b: Scalar[dtype]) raises Never -> Matrix[
    Scalar[dtype]
]:
    """Divides a scalar by every element of a matrix view (`b / a`)."""
    check_quotient[Scalar[dtype]]()
    return _scalar_elementwise_view[func=_rdiv_op[dtype]](a, b)


# ===---------------------------------------------------------------------- ===#
# Multiplicative and extremal reductions
# ===---------------------------------------------------------------------- ===#
# `prod`, `min` and `max` are the same walk as `sum` in
# `routines/statistics.mojo` with another kernel. `min` and `max` raise on an
# empty operand instead of returning a value that no element justifies.
#
# A NaN wins, as in NumPy. Here `a` is the result so far and `b` is the next
# element. Every comparison with a NaN is false, so `a if a < b else b` alone
# returns `b` when a NaN is involved: it keeps a NaN in `b`, but replaces a NaN
# in `a` by the next element. The test `a != a` keeps a NaN in `a`: only a NaN
# is unequal to itself, so for an integer dtype the test is always false.


def _mul_op[
    dtype: DType, w: Int
](a: SIMD[dtype, w], b: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return a * b


def _min_op[
    dtype: DType, w: Int
](a: SIMD[dtype, w], b: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return (a.lt(b) | a.ne(a)).select(a, b)


def _max_op[
    dtype: DType, w: Int
](a: SIMD[dtype, w], b: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return (a.gt(b) | a.ne(a)).select(a, b)


comptime _NO_MASK = (
    "`prod` does not take a mask. Use `all`, or convert the mask with `astype`."
)


def prod[
    dtype: DType, origin: Origin[mut=False], //
](a: MatrixView[Scalar[dtype], origin]) -> Scalar[dtype]:
    """Multiplies every element of a matrix or view.

    Parameters:
        dtype: The data type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to reduce.

    Returns:
        The product of all elements, or one if the operand is empty.
    """
    comptime assert dtype != DType.bool, _NO_MASK
    return fold_simd[func=_mul_op[dtype, ...]](a, Scalar[dtype](1))


def prod[
    dtype: DType, origin: Origin[mut=False], //
](a: MatrixView[Scalar[dtype], origin], axis: Int) raises -> Matrix[
    Scalar[dtype]
]:
    """Multiplies along one axis.

    Parameters:
        dtype: The data type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to reduce.
        axis: The dimension to remove. 0 returns `1 x ncols`, 1 returns
            `nrows x 1`.

    Returns:
        A new matrix holding one product per lane.

    Raises:
        ValueError: If `axis` is neither 0 nor 1.
    """
    comptime assert dtype != DType.bool, _NO_MASK
    check_axis(axis, "prod()")
    return lanes_to_matrix[dtype](
        fold_axis[func=_mul_op[dtype, ...]](a, axis, Scalar[dtype](1)), axis
    )


def min[
    dtype: DType, origin: Origin[mut=False], //
](a: MatrixView[Scalar[dtype], origin]) raises -> Scalar[dtype]:
    """Returns the smallest element of a matrix or view.

    Parameters:
        dtype: The data type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to reduce.

    Returns:
        The smallest element, or NaN if any element is NaN.

    Raises:
        ValueError: If the operand is empty.
    """
    if a.size() == 0:
        raise ValueError(
            function="min()", message="Cannot reduce an empty matrix."
        )
    return fold_simd[func=_min_op[dtype, ...]](a, Scalar[dtype].max)


def min[
    dtype: DType, origin: Origin[mut=False], //
](a: MatrixView[Scalar[dtype], origin], axis: Int) raises -> Matrix[
    Scalar[dtype]
]:
    """Returns the smallest element along one axis.

    Parameters:
        dtype: The data type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to reduce.
        axis: The dimension to remove. 0 returns `1 x ncols`, 1 returns
            `nrows x 1`.

    Returns:
        A new matrix holding one minimum per lane, NaN for a lane holding
        one.

    Raises:
        ValueError: If `axis` is neither 0 nor 1, or the operand is empty.
    """
    if a.size() == 0:
        raise ValueError(
            function="min()", message="Cannot reduce an empty matrix."
        )
    check_axis(axis, "min()")
    return lanes_to_matrix[dtype](
        fold_axis[func=_min_op[dtype, ...]](a, axis, Scalar[dtype].max), axis
    )


def max[
    dtype: DType, origin: Origin[mut=False], //
](a: MatrixView[Scalar[dtype], origin]) raises -> Scalar[dtype]:
    """Returns the largest element of a matrix or view.

    Parameters:
        dtype: The data type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to reduce.

    Returns:
        The largest element, or NaN if any element is NaN.

    Raises:
        ValueError: If the operand is empty.
    """
    if a.size() == 0:
        raise ValueError(
            function="max()", message="Cannot reduce an empty matrix."
        )
    return fold_simd[func=_max_op[dtype, ...]](a, Scalar[dtype].min)


def max[
    dtype: DType, origin: Origin[mut=False], //
](a: MatrixView[Scalar[dtype], origin], axis: Int) raises -> Matrix[
    Scalar[dtype]
]:
    """Returns the largest element along one axis.

    Parameters:
        dtype: The data type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to reduce.
        axis: The dimension to remove. 0 returns `1 x ncols`, 1 returns
            `nrows x 1`.

    Returns:
        A new matrix holding one maximum per lane, NaN for a lane holding
        one.

    Raises:
        ValueError: If `axis` is neither 0 nor 1, or the operand is empty.
    """
    if a.size() == 0:
        raise ValueError(
            function="max()", message="Cannot reduce an empty matrix."
        )
    check_axis(axis, "max()")
    return lanes_to_matrix[dtype](
        fold_axis[func=_max_op[dtype, ...]](a, axis, Scalar[dtype].min), axis
    )


def cumprod[
    dtype: DType, origin: Origin[mut=False], //
](a: MatrixView[Scalar[dtype], origin]) raises Never -> Matrix[Scalar[dtype]]:
    """Returns the running product over every element, in row-major order.

    Parameters:
        dtype: The data type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to scan.

    Returns:
        A new C-contiguous matrix with the same shape as the input.
    """
    var result = Matrix[Scalar[dtype]](a.nrows(), a.ncols(), a.ncols(), 1)
    var acc = Scalar[dtype](1)
    var k = 0
    for i in range(a.nrows()):
        for j in range(a.ncols()):
            acc *= a[i, j]
            result._data[k] = acc
            k += 1
    return result^


def cumprod[
    dtype: DType, origin: Origin[mut=False], //
](a: MatrixView[Scalar[dtype], origin], axis: Int) raises -> Matrix[
    Scalar[dtype]
]:
    """Returns the running product along one axis.

    Parameters:
        dtype: The data type of the matrix elements.
        origin: The origin of the operand.

    Args:
        a: The matrix or view to scan.
        axis: The dimension to accumulate along. 0 runs down each column,
            1 runs across each row.

    Returns:
        A new C-contiguous matrix with the same shape as the input.

    Raises:
        ValueError: If `axis` is neither 0 nor 1.
    """
    check_axis(axis, "cumprod()")

    var result = Matrix[Scalar[dtype]](a.nrows(), a.ncols(), a.ncols(), 1)
    if axis == 0:
        for j in range(a.ncols()):
            var acc = Scalar[dtype](1)
            for i in range(a.nrows()):
                acc *= a[i, j]
                result._data[i * a.ncols() + j] = acc
    else:
        for i in range(a.nrows()):
            var acc = Scalar[dtype](1)
            for j in range(a.ncols()):
                acc *= a[i, j]
                result._data[i * a.ncols() + j] = acc
    return result^


# ===---------------------------------------------------------------------- ===#
# Arbitrary-precision element-wise operations
# ===---------------------------------------------------------------------- ===#
# The same routine names again, for the element types that carry their
# arithmetic in `decimo.Numeric` rather than in a vector instruction:
# `BigInt`, `BigDecimal` and `Decimal128`. Each is one overload away from its
# scalar twin, and no type matches both, so `add(a, b)` is the same
# call whichever kind of element the operands hold.
#
# There is no SIMD path and no `parallelize` here, and that is not an omission.
# A `BigInt` addition allocates, so the loop is memory-bound rather than
# issue-bound: the element-by-element walk below is what the operation costs.


def _elementwise_numeric[
    T: Numeric,
    U: Copyable & Deinitable,
    //,
    func: def(T, T) raises thin -> U,
](a: MatrixView[T, _], b: MatrixView[T, _]) raises -> Matrix[U]:
    """Core element-wise binary operation on two views of the same shape.

    The result is always a freshly allocated, C-contiguous matrix.
    """
    check_same_shape(a, b)
    var buffer = List[U](capacity=a.size())
    for i in range(a.nrows()):
        for j in range(a.ncols()):
            buffer.append(func(a[i, j], b[i, j]))
    return Matrix[U](buffer^, a.nrows(), a.ncols())


def _scalar_elementwise_numeric[
    T: Numeric, U: Copyable & Deinitable, //, func: def(T, T) raises thin -> U
](a: MatrixView[T, _], b: T) raises -> Matrix[U]:
    """Core scalar-matrix element-wise operation on one view."""
    var buffer = List[U](capacity=a.size())
    for i in range(a.nrows()):
        for j in range(a.ncols()):
            buffer.append(func(a[i, j], b))
    return Matrix[U](buffer^, a.nrows(), a.ncols())


def add[
    T: Numeric, //
](a: MatrixView[T, _], b: MatrixView[T, _]) raises -> Matrix[T]:
    """Element-wise addition of two matrices or views.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, of the same shape.

    Returns:
        A new matrix with `a + b` for every element.

    Raises:
        ValueError: If the shapes differ.
    """
    return _elementwise_numeric[func=T.__add__](a, b)


def sub[
    T: Numeric, //
](a: MatrixView[T, _], b: MatrixView[T, _]) raises -> Matrix[T]:
    """Element-wise subtraction of two matrices or views.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, of the same shape.

    Returns:
        A new matrix with `a - b` for every element.

    Raises:
        ValueError: If the shapes differ.
    """
    return _elementwise_numeric[func=T.__sub__](a, b)


def mul[
    T: Numeric, //
](a: MatrixView[T, _], b: MatrixView[T, _]) raises -> Matrix[T]:
    """Element-wise multiplication of two matrices or views.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, of the same shape.

    Returns:
        A new matrix with `a * b` for every element.

    Raises:
        ValueError: If the shapes differ.
    """
    return _elementwise_numeric[func=T.__mul__](a, b)


def div[
    T: Numeric, //
](a: MatrixView[T, _], b: MatrixView[T, _]) raises -> Matrix[T]:
    """Element-wise division of two matrices or views.

    Integers are refused at compile time, as the quotient would be truncated.

    Args:
        a: The first matrix or view.
        b: The second matrix or view, of the same shape.

    Returns:
        A new matrix with `a / b` for every element.

    Raises:
        ValueError: If the shapes differ.
    """
    check_quotient[T]()
    return _elementwise_numeric[func=T.__truediv__](a, b)


def add[T: Numeric, //](a: MatrixView[T, _], b: T) raises -> Matrix[T]:
    """Adds a value to every element of a matrix or view.

    Args:
        a: The matrix or view.
        b: The number to combine with every element.

    Returns:
        A new matrix with `a + b` for every element.
    """
    return _scalar_elementwise_numeric[func=T.__add__](a, b)


def sub[T: Numeric, //](a: MatrixView[T, _], b: T) raises -> Matrix[T]:
    """Subtracts a value from every element of a matrix or view.

    Args:
        a: The matrix or view.
        b: The number to combine with every element.

    Returns:
        A new matrix with `a - b` for every element.
    """
    return _scalar_elementwise_numeric[func=T.__sub__](a, b)


def mul[T: Numeric, //](a: MatrixView[T, _], b: T) raises -> Matrix[T]:
    """Multiplies every element of a matrix or view by a value.

    Args:
        a: The matrix or view.
        b: The number to combine with every element.

    Returns:
        A new matrix with `a * b` for every element.
    """
    return _scalar_elementwise_numeric[func=T.__mul__](a, b)


def div[T: Numeric, //](a: MatrixView[T, _], b: T) raises -> Matrix[T]:
    """Divides every element of a matrix or view by a value.

    Args:
        a: The matrix or view.
        b: The number to combine with every element.

    Returns:
        A new matrix with `a / b` for every element.
    """
    check_quotient[T]()
    return _scalar_elementwise_numeric[func=T.__truediv__](a, b)


def neg[T: Numeric, //](a: MatrixView[T, _]) raises -> Matrix[T]:
    """Negates every element of a matrix or view.

    Args:
        a: The matrix or view.

    Returns:
        A new matrix with `-a` for every element.
    """
    var buffer = List[T](capacity=a.nrows() * a.ncols())
    for i in range(a.nrows()):
        for j in range(a.ncols()):
            buffer.append(-a[i, j])
    return Matrix[T](buffer^, a.nrows(), a.ncols())


def _rsub_numeric[T: Numeric](a: T, b: T) raises -> T:
    return b - a


def _rdiv_numeric[T: Numeric](a: T, b: T) raises -> T:
    return b / a


def _rsub[T: Numeric, //](a: MatrixView[T, _], b: T) raises -> Matrix[T]:
    """Subtracts every element of a matrix or view from a value."""
    return _scalar_elementwise_numeric[func=_rsub_numeric[T]](a, b)


def _rdiv[T: Numeric, //](a: MatrixView[T, _], b: T) raises -> Matrix[T]:
    """Divides a value by every element of a matrix or view."""
    check_quotient[T]()
    return _scalar_elementwise_numeric[func=_rdiv_numeric[T]](a, b)


def matmul[
    T: Numeric, //
](a: MatrixView[T, _], b: MatrixView[T, _]) raises -> Matrix[T]:
    """Performs matrix multiplication.

    A plain triple loop: the time is spent in the arithmetic of the elements,
    whatever the layout of the operands.

    Args:
        a: The left operand, M x K.
        b: The right operand, K x N.

    Returns:
        The M x N product.

    Raises:
        ValueError: If the inner dimensions do not match.
    """
    _check_inner_dimensions(a, b)
    var M = a.nrows()
    var N = b.ncols()
    var K = a.ncols()
    var buffer = List[T](capacity=M * N)
    for i in range(M):
        for j in range(N):
            var acc = T.zero()
            for k in range(K):
                acc = acc + a[i, k] * b[k, j]
            buffer.append(acc^)
    return Matrix[T](buffer^, M, N)
