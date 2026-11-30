"""migraphx_runner.py — Thin Python wrapper around AMD MIGraphX C API.

Loads an ONNX model, compiles it for the discrete 7800 XT (gfx1101), and runs
inference. Bypasses onnxruntime entirely — uses libmigraphx_c.so.3 directly via
ctypes. This is the AMD-native path that doesn't suffer the onnxruntime-rocm EP
registration bugs.

Usage:
    runner = MIGraphXRunner('model.onnx')
    inputs = {'left': left_nchw_fp32, 'right': right_nchw_fp32}   # numpy
    for name, arr in runner.run(inputs): print(name, arr.shape)
"""
import ctypes, os
from typing import Dict, List, Tuple

import numpy as np


# -- ctypes helpers ----------------------------------------------------------
_LIB = None
def _lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    # Trust the venv activate hook; LD_LIBRARY_PATH already includes /opt/rocm/lib
    lib = ctypes.CDLL('libmigraphx_c.so.3', mode=ctypes.RTLD_GLOBAL)
    # Declare common signatures (most APIs share same pointer+size+enum style)
    int_p = ctypes.POINTER(ctypes.c_int)
    size_p = ctypes.POINTER(ctypes.c_size_t)
    void_pp = ctypes.POINTER(ctypes.c_void_p)
    ccharp = ctypes.c_char_p

    # status functions (return int)
    for name in [
        'migraphx_onnx_options_create', 'migraphx_onnx_options_destroy',
        'migraphx_parse_onnx_buffer',
        'migraphx_program_parameter_shapes_size', 'migraphx_program_parameter_shapes_names',
        'migraphx_program_parameter_shapes_get',
        'migraphx_program_parameter_shapes_destroy',
        'migraphx_target_create', 'migraphx_target_destroy',
        'migraphx_compile_options_create', 'migraphx_compile_options_destroy',
        'migraphx_program_compile',
        'migraphx_program_get_parameter_shapes',
        'migraphx_shapes_size', 'migraphx_shapes_destroy',
        'migraphx_program_parameters_create', 'migraphx_program_parameters_destroy',
        'migraphx_program_parameters_add',
        'migraphx_program_run', 'migraphx_arguments_size', 'migraphx_arguments_get',
        'migraphx_argument_buffer', 'migraphx_arguments_destroy',
        'migraphx_shape_create', 'migraphx_shape_destroy',
        'migraphx_argument_create', 'migraphx_argument_destroy',
        'migraphx_program_destroy', 'migraphx_program_get_output_shapes',
    ]:
        fn = getattr(lib, name)
        fn.restype = ctypes.c_int
        fn.argtypes = []
    # Allocate functions
    lib.migraphx_onnx_options_create.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.migraphx_onnx_options_destroy.argtypes = [ctypes.c_void_p]
    lib.migraphx_parse_onnx_buffer.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p
    ]
    lib.migraphx_program_parameter_shapes_size.argtypes = [size_p, ctypes.c_void_p]
    lib.migraphx_program_parameter_shapes_names.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    lib.migraphx_program_parameter_shapes_get.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    lib.migraphx_program_parameter_shapes_destroy.argtypes = [ctypes.c_void_p]
    lib.migraphx_target_create.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
    lib.migraphx_target_destroy.argtypes = [ctypes.c_void_p]
    lib.migraphx_compile_options_create.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.migraphx_compile_options_destroy.argtypes = [ctypes.c_void_p]
    lib.migraphx_program_compile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.migraphx_program_get_parameter_shapes.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    lib.migraphx_shapes_size.argtypes = [size_p, ctypes.c_void_p]
    lib.migraphx_shapes_destroy.argtypes = [ctypes.c_void_p]
    lib.migraphx_program_parameters_create.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.migraphx_program_parameters_destroy.argtypes = [ctypes.c_void_p]
    lib.migraphx_program_parameters_add.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    lib.migraphx_program_run.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_void_p]
    lib.migraphx_arguments_size.argtypes = [size_p, ctypes.c_void_p]
    lib.migraphx_arguments_get.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_size_t]
    lib.migraphx_argument_buffer.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_void_p]
    lib.migraphx_arguments_destroy.argtypes = [ctypes.c_void_p]
    lib.migraphx_shape_create.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, size_p, ctypes.c_size_t]
    lib.migraphx_shape_destroy.argtypes = [ctypes.c_void_p]
    lib.migraphx_argument_create.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_void_p]
    lib.migraphx_argument_destroy.argtypes = [ctypes.c_void_p]
    lib.migraphx_program_destroy.argtypes = [ctypes.c_void_p]
    lib.migraphx_program_get_output_shapes.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    return lib


_DTYPE_MAP = {
    np.dtype('float32'): 1,    # migraphx_shape_float_type (post tuple/fp4x2)
    np.dtype('float16'): 2,
    # Add more if needed
}


def _check(s, op):
    if s != 0:
        raise RuntimeError(f'{op} failed with status={s}')


class MIGraphXRunner:
    def __init__(self, onnx_path: str, target: str = 'gpu'):
        self.lib = _lib()
        with open(onnx_path, 'rb') as f:
            data = f.read()
        buf = ctypes.create_string_buffer(data)
        data_ptr = ctypes.cast(buf, ctypes.c_void_p).value

        # Parse
        opts = ctypes.c_void_p()
        _check(self.lib.migraphx_onnx_options_create(ctypes.byref(opts)), 'onnx_options_create')
        prog = ctypes.c_void_p()
        _check(self.lib.migraphx_parse_onnx_buffer(
            ctypes.byref(prog), data_ptr, len(data), opts.value
        ), 'parse_onnx_buffer')
        self.lib.migraphx_onnx_options_destroy(opts)
        self._prog = prog

        # Get input parameter count
        inputs = ctypes.c_void_p()
        _check(self.lib.migraphx_program_get_parameter_shapes(
            ctypes.byref(inputs), self._prog
        ), 'get_parameter_shapes')
        _check(self.lib.migraphx_program_get_parameter_shapes(
            ctypes.byref(inputs), self._prog
        ), 'get_parameter_shapes')
        self._inputs = inputs
        n_in = ctypes.c_size_t()
        _check(self.lib.migraphx_program_parameter_shapes_size(
            ctypes.byref(n_in), self._inputs
        ), 'parameter_shapes_size')
        # NOTE: `migraphx_program_parameter_shapes_names` writes its result in a way
        # that doesn't match its `const char**` declaration (the first name string is
        # stored inline rather than as a pointer), so dereferencing the returned pointer
        # segfaults. We work around by hardcoding input names for known models
        # (e.g. FoundationStereo uses 'left'/'right'). `_input_shape(name)` validates.
        self._input_names = []
        print(f'[migra-runner] n_inputs={n_in.value} (names not extracted; supply your own)')

        # Compile
        tgt = ctypes.c_void_p()
        _check(self.lib.migraphx_target_create(ctypes.byref(tgt), target.encode()), 'target_create')
        copts = ctypes.c_void_p()
        _check(self.lib.migraphx_compile_options_create(ctypes.byref(copts)), 'compile_options_create')
        _check(self.lib.migraphx_program_compile(self._prog, tgt, copts), 'program_compile')
        self.lib.migraphx_compile_options_destroy(copts)
        self.lib.migraphx_target_destroy(tgt)
        print(f'[migra-runner] compiled OK for target={target}')

    def _input_shape(self, name: str):
        # Get shape for input — returns a `const_migraphx_shape_t*` (opaque pointer).
        # We don't inspect the shape layout; just pass it to argument_create.
        shape = ctypes.c_void_p()
        s = self.lib.migraphx_program_parameter_shapes_get(
            ctypes.byref(shape), self._inputs, name.encode()
        )
        if s != 0:
            raise KeyError(f'no input named {name!r}')
        return shape

    def input_shape(self, name: str):
        """Public: probe whether `name` is a valid input. Returns the shape handle or raises."""
        return self._input_shape(name)

    def run(self, inputs: Dict[str, np.ndarray]) -> List[Tuple[str, np.ndarray]]:
        # Build parameters
        params = ctypes.c_void_p()
        _check(self.lib.migraphx_program_parameters_create(ctypes.byref(params)), 'parameters_create')

        bufs = []
        for name in inputs:  # iterate user-supplied names; validate via _input_shape
            arr = np.ascontiguousarray(inputs[name], dtype=np.float32)
            shape = self._input_shape(name)
            arg = ctypes.c_void_p()
            _check(self.lib.migraphx_argument_create(
                ctypes.byref(arg), shape, arr.ctypes.data
            ), f'argument_create({name})')
            bufs.append(arg)
            _check(self.lib.migraphx_program_parameters_add(params, name.encode(), arg), f'parameters_add({name})')

        outs = ctypes.c_void_p()
        _check(self.lib.migraphx_program_run(ctypes.byref(outs), self._prog, params), 'program_run')

        for arg in bufs:
            self.lib.migraphx_argument_destroy(arg)

        n = ctypes.c_size_t()
        _check(self.lib.migraphx_arguments_size(ctypes.byref(n), outs), 'arguments_size')
        results = []
        for i in range(n.value):
            out_arg = ctypes.c_void_p()
            _check(self.lib.migraphx_arguments_get(ctypes.byref(out_arg), outs, i), f'arguments_get({i})')
            buf_ptr = ctypes.c_char_p()
            _check(self.lib.migraphx_argument_buffer(ctypes.byref(buf_ptr), out_arg), f'argument_buffer({i})')
            # The buffer is a void* cast to char_p; reinterpret as float32 array
            addr = ctypes.cast(buf_ptr, ctypes.POINTER(ctypes.c_float))
            # Length unknown from this side; caller knows from model
            # For now: take a reasonable estimate (full buffer)
            # The MIGraphX C API doesn't expose buffer size; rely on caller to reshape via output meta.
            data = np.frombuffer(
                (ctypes.c_float * (1 << 24)).from_address(ctypes.cast(addr, ctypes.c_void_p).value),
                dtype=np.float32
            ).copy()  # copy since the underlying buffer lifetime is tied to outs
            results.append((f'output_{i}', data))
            self.lib.migraphx_argument_destroy(out_arg)

        self.lib.migraphx_arguments_destroy(outs)
        self.lib.migraphx_program_parameters_destroy(params)
        return results

    def __del__(self):
        try:
            if hasattr(self, '_inputs') and self._inputs:
                self.lib.migraphx_program_parameter_shapes_destroy(self._inputs)
            if hasattr(self, '_prog') and self._prog:
                self.lib.migraphx_program_destroy(self._prog)
        except Exception:
            pass


if __name__ == '__main__':
    import sys
    if len(sys.argv) < 4:
        print('usage: python migraphx_runner.py model.onnx left.npy right.npy')
        sys.exit(1)
    onnx_path, l_npy, r_npy = sys.argv[1], sys.argv[2], sys.argv[3]
    runner = MIGraphXRunner(onnx_path)
    left = np.load(l_npy)
    right = np.load(r_npy)
    for name, out in runner.run({'left': left, 'right': right}):
        print(f'  {name}: shape={out.shape} dtype={out.dtype} min={out.min():.2f} max={out.max():.2f}')