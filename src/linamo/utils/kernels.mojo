"""
The inner loops shared by the matrix product and the decompositions.

Each works on `n` consecutive scalars behind a pointer. The caller guarantees
the range, so no bounds check keeps the compiler from using vector
instructions. Every loop steps down through three widths: as many registers as
fit, one register, one element. Without the middle step a row of 31 elements
would run entirely one by one.
"""

from std.sys import CompilationTarget

from linamo.utils.element import native_width

comptime _REGISTERS = 16 if (
    CompilationTarget.has_neon() or CompilationTarget.has_avx512f()
) else 8
"""Half of the vector registers: each lane needs an operand and a result."""


@always_inline
def at[
    dtype: DType, //
](mut a: List[Scalar[dtype]], index: Int) -> Pointer[
    Scalar[dtype], MutAnyOrigin
]:
    """Points at one element of a buffer.

    The origin is dropped because two rows of one buffer are passed together.
    """
    return rebind[Pointer[Scalar[dtype], MutAnyOrigin]](
        a.unsafe_ptr().unsafe_offset(index)
    )


@always_inline
def dot[
    dtype: DType, //
](x: Pointer[Scalar[dtype], _], y: Pointer[Scalar[dtype], _], n: Int) -> Scalar[
    dtype
]:
    """Returns the sum of `x[i] * y[i]`."""
    comptime native = native_width[dtype]()
    var result = Scalar[dtype](0)
    var i = 0
    comptime for step in range(3):
        comptime w = [_REGISTERS * native, native, 1][step]
        if i + w <= n:
            var acc = SIMD[dtype, w](0)
            while i + w <= n:
                acc += x.unsafe_load[width=w](i) * y.unsafe_load[width=w](i)
                i += w
            result += acc.reduce_add()
    return result


@always_inline
def add_scaled[
    dtype: DType, o: Origin[mut=True], //
](
    y: Pointer[Scalar[dtype], o],
    factor: Scalar[dtype],
    x: Pointer[Scalar[dtype], _],
    n: Int,
):
    """Adds `factor * x[i]` to `y[i]`."""
    comptime native = native_width[dtype]()
    var i = 0
    comptime for step in range(3):
        comptime w = [_REGISTERS * native, native, 1][step]
        while i + w <= n:
            y.unsafe_store(
                i,
                y.unsafe_load[width=w](i) + factor * x.unsafe_load[width=w](i),
            )
            i += w


@always_inline
def rotate[
    dtype: DType, //
](
    x: Pointer[Scalar[dtype], MutAnyOrigin],
    y: Pointer[Scalar[dtype], MutAnyOrigin],
    n: Int,
    cs: Scalar[dtype],
    sn: Scalar[dtype],
):
    """Replaces `(x[i], y[i])` by `(cs x - sn y, sn x + cs y)`."""
    comptime native = native_width[dtype]()
    var i = 0
    comptime for step in range(3):
        comptime w = [_REGISTERS // 2 * native, native, 1][step]
        while i + w <= n:
            var a = x.unsafe_load[width=w](i)
            var b = y.unsafe_load[width=w](i)
            x.unsafe_store(i, cs * a - sn * b)
            y.unsafe_store(i, sn * a + cs * b)
            i += w
