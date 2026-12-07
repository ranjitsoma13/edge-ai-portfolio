"""Run a TensorRT engine without PyTorch or pycuda.

No PyTorch, no pycuda: GPU memory comes from libcudart through ctypes. This keeps
the device image small (the full TensorRT library and PyTorch are several GB).
"""
import ctypes
import ctypes.util
import glob

import numpy as np

import importlib
import os

# EDGEDET_TRT picks the TensorRT runtime: "tensorrt" (full, default), "tensorrt_lean"
# or "tensorrt_dispatch". See README note on why the lean runtime isn't the default.
trt = importlib.import_module(os.environ.get("EDGEDET_TRT", "tensorrt"))

_H2D, _D2H = 1, 2


def _load_cudart():
    candidates = [ctypes.util.find_library("cudart")]
    candidates += sorted(glob.glob("/usr/local/cuda*/targets/*/lib/libcudart.so*"), reverse=True)
    candidates += ["libcudart.so.13", "libcudart.so"]
    for name in candidates:
        if not name:
            continue
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise OSError("libcudart not found")


_cudart = _load_cudart()
_cudart.cudaGetErrorString.restype = ctypes.c_char_p


def _check(err):
    if err != 0:
        raise RuntimeError(f"CUDA error {err}: {_cudart.cudaGetErrorString(err).decode()}")


_NP_DTYPE = {"FLOAT": np.float32, "HALF": np.float16, "INT32": np.int32, "INT8": np.int8,
             "BOOL": np.bool_, "UINT8": np.uint8, "INT64": np.int64}


class Engine:
    """One engine, one execution context, fixed-shape inputs and outputs.

    Inputs and outputs live in page-locked host buffers exposed as NumPy arrays
    (engine.inputs[name], engine.outputs[name]); infer() copies them to and from
    the GPU and runs the engine on one CUDA stream.
    """

    def __init__(self, path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        if trt.__name__ == "tensorrt_dispatch":
            self.runtime.engine_host_code_allowed = True   # engine carries its own lean runtime
        with open(path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"could not load engine {path} (TensorRT {trt.__version__})")
        self.context = self.engine.create_execution_context()
        stream = ctypes.c_void_p()
        _check(_cudart.cudaStreamCreate(ctypes.byref(stream)))
        self.stream = stream
        self.inputs, self.outputs, self._bufs = {}, {}, []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = np.dtype(_NP_DTYPE[self.engine.get_tensor_dtype(name).name])
            nbytes = int(np.prod(shape)) * dtype.itemsize
            host, dev = ctypes.c_void_p(), ctypes.c_void_p()
            _check(_cudart.cudaMallocHost(ctypes.byref(host), ctypes.c_size_t(nbytes)))
            _check(_cudart.cudaMalloc(ctypes.byref(dev), ctypes.c_size_t(nbytes)))
            arr = np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(host.value))
            arr = arr.view(dtype).reshape(shape)
            self.context.set_tensor_address(name, dev.value)
            is_input = self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
            (self.inputs if is_input else self.outputs)[name] = arr
            self._bufs.append((name, is_input, host, dev, nbytes))

    def infer(self):
        for _, is_input, host, dev, n in self._bufs:
            if is_input:
                _check(_cudart.cudaMemcpyAsync(dev, host, ctypes.c_size_t(n), _H2D, self.stream))
        if not self.context.execute_async_v3(self.stream.value):
            raise RuntimeError("TensorRT execution failed")
        for _, is_input, host, dev, n in self._bufs:
            if not is_input:
                _check(_cudart.cudaMemcpyAsync(host, dev, ctypes.c_size_t(n), _D2H, self.stream))
        _check(_cudart.cudaStreamSynchronize(self.stream))

    def close(self):
        for _, _, host, dev, _ in self._bufs:
            _cudart.cudaFreeHost(host)
            _cudart.cudaFree(dev)
        self._bufs = []
        self.inputs, self.outputs = {}, {}
        self.context = None
        self.engine = None
        if self.stream:
            _cudart.cudaStreamDestroy(self.stream)
            self.stream = None
