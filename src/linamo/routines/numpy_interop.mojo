"""
Numpy interoperability for Linamo.

Provides functions to convert between numpy ndarrays and Linamo matrices:

- `from_numpy()`: Create a Matrix from a 2D numpy ndarray (data copy).
- `to_numpy()`: Export a Matrix to a numpy ndarray (data copy).
"""

from std.python import Python, PythonObject
from std.memory import unsafe_memcpy

from linamo.errors import ValueError
from linamo.types.matrix import Matrix
from linamo.types.matrix_view import MatrixView


# ===----------------------------------------------------------------------===#
# numpy → Matrix
# ===----------------------------------------------------------------------===#


def from_numpy[
    dtype: DType = DType.float64, //, T: Copyable & Deinitable = Scalar[dtype]
](data: PythonObject) raises -> Matrix[Scalar[dtype]] where T == Scalar[dtype]:
    """Create a Matrix from a numpy ndarray.

    The numpy array must be 2D. Data is copied from numpy memory into
    a new Matrix (the Matrix owns its own data). The resulting Matrix
    is always C-contiguous regardless of the numpy array's memory layout.

    Parameters:
        dtype: The dtype behind `T`, deduced rather than written.
        T: The type of the matrix elements. Defaults to `Float64`.

    Args:
        data: A 2D numpy ndarray (PythonObject).

    Raises:
        ValueError: If the array is not 2D or is empty.

    Returns:
        A Matrix[Scalar[dtype]] with the same shape and data as the numpy array.

    Example:
        ```mojo
        from std.python import Python
        from linamo import from_numpy

        def main() raises:
            var np = Python.import_module("numpy")
            var np_arr = np.arange(6.0).reshape(2, 3)
            var mat = from_numpy(np_arr)
        ```
    """
    var np = Python.import_module("numpy")

    # Validate dimensionality
    var ndim = Int(py=data.ndim)
    if ndim != 2:
        raise ValueError(
            function="from_numpy()",
            message=String(
                "Expected a 2D array, got ",
                ndim,
                (
                    "D. Use `arr.reshape(-1, 1)` for a column or"
                    " `arr.reshape(1, -1)` for a row."
                ),
            ),
        )

    var nrows = Int(py=data.shape[0])
    var ncols = Int(py=data.shape[1])

    if nrows == 0 or ncols == 0:
        raise ValueError(function="from_numpy()", message="The array is empty.")

    # Map Mojo DType to numpy dtype for correct interpretation
    var np_dtype = np.dtype(String(dtype))

    # Ensure the array is C-contiguous and the correct dtype
    var np_arr = np.ascontiguousarray(data, dtype=np_dtype)

    if (
        Int(py=np_arr.ndim) != 2
        or Int(py=np_arr.shape[0]) != nrows
        or Int(py=np_arr.shape[1]) != ncols
    ):
        raise ValueError(
            function="from_numpy()",
            message="The shape of the argument is not that of its data.",
        )

    # Get the data pointer from numpy's __array_interface__
    var pointer = np_arr.__array_interface__["data"][0].unsafe_get_as_pointer[
        dtype
    ]()

    # Create Matrix data buffer and copy from numpy memory
    var mat_data = List[Scalar[dtype]](length=nrows * ncols, fill=0)
    unsafe_memcpy(dest=mat_data.unsafe_ptr(), src=pointer, count=nrows * ncols)

    return Matrix[Scalar[dtype]](mat_data^, nrows, ncols)


# ===----------------------------------------------------------------------===#
# Matrix → numpy
# ===----------------------------------------------------------------------===#


def to_numpy[
    dtype: DType, //
](a: MatrixView[Scalar[dtype], _]) raises -> PythonObject:
    """Exports a matrix or view to a numpy ndarray.

    Data is always copied. The resulting numpy array is C-contiguous.

    Parameters:
        dtype: The data type of the matrix elements.

    Args:
        a: The matrix or view to export.

    Returns:
        A numpy ndarray (PythonObject) with the same shape and data.

    Raises:
        Error: If NumPy cannot be imported or has no such dtype.

    Example:
        ```mojo
        from linamo import matrix, to_numpy

        def main() raises:
            var a = matrix[Float64]([[1.0, 2.0], [3.0, 4.0]])
            var np_arr = to_numpy(a)
        ```
    """
    var np = Python.import_module("numpy")

    # Map Mojo DType to numpy dtype
    var np_dtype = np.dtype(String(dtype))

    # Create a numpy array and copy data into it
    var nrows = a.nrows()
    var ncols = a.ncols()
    var result = np.zeros(nrows * ncols, dtype=np_dtype).reshape(nrows, ncols)

    # Get target pointer
    var np_ptr = result.__array_interface__["data"][0].unsafe_get_as_pointer[
        dtype
    ]()

    # For C-contiguous matrix, straight memcpy
    if a.is_c_contiguous():
        unsafe_memcpy(
            dest=np_ptr,
            src=a._data.unsafe_ptr().unsafe_offset(a.offset()),
            count=nrows * ncols,
        )
    else:
        # General case: copy element by element
        for i in range(nrows):
            for j in range(ncols):
                np_ptr[unsafe_offset=i * ncols + j] = a[i, j]

    return result^
