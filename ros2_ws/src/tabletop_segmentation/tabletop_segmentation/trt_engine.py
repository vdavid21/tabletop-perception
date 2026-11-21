"""Minimal TensorRT runner for a fixed-shape, single-input, single-output engine."""
from pathlib import Path

import numpy as np
import tensorrt as trt

try:
    from cuda.bindings import runtime as cudart  # cuda-python 12.6 and later
except ImportError:
    from cuda import cudart  # older cuda-python

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


def cuda_call(result):
    err, *values = result
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA error: {err}")
    return values[0] if values else None


class Engine:
    """Minimal TensorRT runner: one fixed-shape input, one output."""

    def __init__(self, plan_path: Path, input_name: str, output_name: str):
        self.logger = TRT_LOGGER
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(plan_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"could not load {plan_path}")
        self.context = self.engine.create_execution_context()
        self.stream = cuda_call(cudart.cudaStreamCreate())

        self.input_name, self.output_name = input_name, output_name
        self.shapes, self.dtypes, self.device = {}, {}, {}
        for name in (input_name, output_name):
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
            nbytes = int(np.prod(shape)) * dtype.itemsize
            self.device[name] = cuda_call(cudart.cudaMalloc(nbytes))
            self.context.set_tensor_address(name, int(self.device[name]))
            self.shapes[name], self.dtypes[name] = shape, dtype

    def run(self, x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=self.dtypes[self.input_name])
        if x.shape != self.shapes[self.input_name]:
            raise ValueError(f"expected {self.shapes[self.input_name]}, got {x.shape}")
        out = np.empty(self.shapes[self.output_name],
                       dtype=self.dtypes[self.output_name])
        h2d = cudart.cudaMemcpyKind.cudaMemcpyHostToDevice
        d2h = cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost
        cuda_call(cudart.cudaMemcpyAsync(self.device[self.input_name],
                                         x.ctypes.data, x.nbytes, h2d, self.stream))
        if not self.context.execute_async_v3(int(self.stream)):
            raise RuntimeError("inference failed")
        cuda_call(cudart.cudaMemcpyAsync(out.ctypes.data,
                                         self.device[self.output_name],
                                         out.nbytes, d2h, self.stream))
        cuda_call(cudart.cudaStreamSynchronize(self.stream))
        return out

    def close(self) -> None:
        for ptr in self.device.values():
            cuda_call(cudart.cudaFree(ptr))
        cuda_call(cudart.cudaStreamDestroy(self.stream))
