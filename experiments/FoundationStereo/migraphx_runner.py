"""Execute ONNX with the ROCm MIGraphX C ABI v3 and host-backed NumPy tensors.

The caller selects a target explicitly, e.g. MIGraphXRunner(path, target="gpu").
"""
import argparse
import ctypes as ct
import os
from contextlib import ExitStack

import numpy as np


Handle = ct.c_void_p
Size = ct.c_size_t
SizeArray = ct.POINTER(Size)
# migraphx_shape_datatype_t from the ABI v3 header: tuple, fp4x2, bool, half, float.
FLOAT_TYPES = {3: np.dtype("float16"), 4: np.dtype("float32")}


def _library():
    lib = ct.CDLL("libmigraphx_c.so.3")
    out = ct.POINTER(Handle)
    signatures = {
        "onnx_options_create": [out],
        "onnx_options_destroy": [Handle],
        "parse_onnx": [out, ct.c_char_p, Handle],
        "program_destroy": [Handle],
        "program_get_parameter_shapes": [out, Handle],
        "program_parameter_shapes_destroy": [Handle],
        "program_parameter_shapes_size": [ct.POINTER(Size), Handle],
        "program_parameter_shapes_names": [ct.POINTER(ct.c_char_p), Handle],
        "program_parameter_shapes_get": [out, Handle, ct.c_char_p],
        "target_create": [out, ct.c_char_p],
        "target_destroy": [Handle],
        "compile_options_create": [out],
        "compile_options_destroy": [Handle],
        "compile_options_set_offload_copy": [Handle, ct.c_bool],
        "program_compile": [Handle, Handle, Handle],
        "program_parameters_create": [out],
        "program_parameters_destroy": [Handle],
        "program_parameters_add": [Handle, ct.c_char_p, Handle],
        "argument_create": [out, Handle, Handle],
        "argument_destroy": [Handle],
        "program_run": [out, Handle, Handle],
        "arguments_destroy": [Handle],
        "arguments_size": [ct.POINTER(Size), Handle],
        "arguments_get": [out, Handle, Size],
        "argument_shape": [out, Handle],
        "argument_buffer": [out, Handle],
        "shape_lengths": [ct.POINTER(SizeArray), ct.POINTER(Size), Handle],
        "shape_strides": [ct.POINTER(SizeArray), ct.POINTER(Size), Handle],
        "shape_dynamic": [ct.POINTER(ct.c_bool), Handle],
        "shape_type": [ct.POINTER(ct.c_int), Handle],
        "shape_bytes": [ct.POINTER(Size), Handle],
    }
    for name, args in signatures.items():
        fn = getattr(lib, f"migraphx_{name}")
        fn.argtypes = args
        fn.restype = ct.c_int
    return lib


def _call(fn, *args):
    status = fn(*args)
    if status != 0:
        raise RuntimeError(f"{fn.__name__} failed with MIGraphX status {status}")


def _result(fn, result_type, *args):
    result = result_type()
    _call(fn, ct.byref(result), *args)
    return result.value


def _owned(stack, lib, create, destroy, *args):
    handle = _result(getattr(lib, f"migraphx_{create}"), Handle, *args)
    stack.callback(getattr(lib, f"migraphx_{destroy}"), handle)
    return handle


def _extent(fn, shape):
    data, count = SizeArray(), Size()
    _call(fn, ct.byref(data), ct.byref(count), shape)
    return tuple(data[:count.value]) if count.value else ()


def _tensor_layout(lib, shape):
    if _result(lib.migraphx_shape_dynamic, ct.c_bool, shape):
        raise ValueError("This runner requires concrete input/output shapes.")
    type_id = _result(lib.migraphx_shape_type, ct.c_int, shape)
    if type_id not in FLOAT_TYPES:
        raise TypeError(f"Unsupported tensor type {type_id}; expected FP16 or FP32.")
    dtype = FLOAT_TYPES[type_id]
    dims = _extent(lib.migraphx_shape_lengths, shape)
    strides = tuple(n * dtype.itemsize for n in _extent(lib.migraphx_shape_strides, shape))
    size = _result(lib.migraphx_shape_bytes, Size, shape)
    return dtype, dims, strides, size


def _copy_host_output(address, size, dtype, dims, strides):
    if 0 in dims:
        return np.empty(0, dtype=dtype)
    if not address or not size:
        raise ValueError("MIGraphX returned an empty buffer for a nonempty tensor")
    buffer = (ct.c_ubyte * size).from_address(address)
    # NumPy validates the requested shape and strides against the buffer size.
    return np.ndarray(dims, dtype=dtype, buffer=buffer, strides=strides).flatten()


class MIGraphXRunner:
    def __init__(self, onnx_path: str, target: str):
        self.lib = lib = _library()
        with ExitStack() as owned, ExitStack() as temporary:
            options = _owned(temporary, lib, "onnx_options_create", "onnx_options_destroy")
            self._prog = _owned(owned, lib, "parse_onnx", "program_destroy", os.fsencode(onnx_path), options)
            tgt = _owned(temporary, lib, "target_create", "target_destroy", target.encode())
            opts = _owned(temporary, lib, "compile_options_create", "compile_options_destroy")
            # The C API receives host input pointers and must return host output pointers.
            _call(lib.migraphx_compile_options_set_offload_copy, opts, True)
            _call(lib.migraphx_program_compile, self._prog, tgt, opts)
            self._inputs = _owned(owned, lib, "program_get_parameter_shapes",
                                  "program_parameter_shapes_destroy", self._prog)
            count = _result(lib.migraphx_program_parameter_shapes_size, Size, self._inputs)
            names = (ct.c_char_p * count)()
            if count:
                _call(lib.migraphx_program_parameter_shapes_names, names, self._inputs)
            self.input_names = {name.decode() for name in names}
            self._resources = owned.pop_all()

    def close(self):
        self._resources.close()
        self._prog = None
        self._inputs = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        if hasattr(self, "_resources"):
            self.close()

    def input_shape(self, name: str):
        if self._prog is None:
            raise RuntimeError("Runner is closed")
        if name not in self.input_names:
            raise KeyError(f"Unknown input {name!r}")
        return ct.c_void_p(_result(self.lib.migraphx_program_parameter_shapes_get, Handle,
                                   self._inputs, name.encode()))

    def run(self, inputs: dict[str, np.ndarray]):
        if self._prog is None:
            raise RuntimeError("Runner is closed")
        if inputs.keys() != self.input_names:
            raise ValueError(f"Expected model inputs {sorted(self.input_names)}.")
        lib = self.lib
        # MIGraphX borrows the input buffers until the synchronous run completes.
        host_inputs = []
        with ExitStack() as stack:
            params = _owned(stack, lib, "program_parameters_create", "program_parameters_destroy")
            for name, value in inputs.items():
                shape = self.input_shape(name)
                dtype, dims, strides, size = _tensor_layout(lib, shape)
                arr = np.ascontiguousarray(value, dtype=dtype)
                if arr.shape != dims or arr.nbytes != size or any(
                    d > 1 and a != b for d, a, b in zip(dims, arr.strides, strides, strict=True)
                ):
                    raise ValueError(f"Input {name!r} needs a packed {dtype} array of shape {dims}")
                host_inputs.append(arr)
                arg = _owned(stack, lib, "argument_create", "argument_destroy", shape, arr.ctypes.data)
                _call(lib.migraphx_program_parameters_add, params, name.encode(), arg)
            outputs = _owned(stack, lib, "program_run", "arguments_destroy", self._prog, params)
            count = _result(lib.migraphx_arguments_size, Size, outputs)
            results = []
            for i in range(count):
                # argument and shape are borrowed from the outputs collection.
                arg = _result(lib.migraphx_arguments_get, Handle, outputs, i)
                shape = _result(lib.migraphx_argument_shape, Handle, arg)
                dtype, dims, strides, size = _tensor_layout(lib, shape)
                address = _result(lib.migraphx_argument_buffer, Handle, arg) if size else None
                array = _copy_host_output(address, size, dtype, dims, strides)
                results.append((f"output_{i}", array))
            return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("left")
    parser.add_argument("right")
    parser.add_argument("--target", choices=("gpu", "ref"), required=True)
    args = parser.parse_args()
    with MIGraphXRunner(args.model, target=args.target) as runner:
        for name, tensor in runner.run({"left": np.load(args.left), "right": np.load(args.right)}):
            print(f"{name}: {tensor.size} values, dtype={tensor.dtype}")
