"""Thin CUDA driver-API runtime: NVRTC compiles kernels.cu to PTX, the driver JIT-loads it, and kernels are
launched on torch's current stream (so torch.cuda.graph can capture them). Torch owns memory and the context."""

import ctypes
import hashlib
from pathlib import Path
import site

import torch
from cuda.bindings import driver, nvrtc

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"


def _check(result):
    err = result[0]
    if isinstance(err, nvrtc.nvrtcResult):
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"NVRTC error {err}")
    elif err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver error {err}")
    return result[1] if len(result) == 2 else result[1:]


def _include_dir():
    for root in site.getsitepackages():
        candidate = Path(root) / "nvidia" / "cu13" / "include"
        if candidate.exists():
            return candidate
    raise RuntimeError("CUDA headers (nvidia/cu13/include) not found")


def compile_ptx(source: str, defines: dict, arch: str) -> bytes:
    """NVRTC -> PTX, cached in engine/build by source hash + options."""
    options = [f"--gpu-architecture={arch}", "--std=c++17", f"-I{_include_dir()}", "-lineinfo"]
    options += [f"-D{k}={v}" for k, v in sorted(defines.items())]
    key = hashlib.sha256((source + "\n".join(options)).encode()).hexdigest()[:16]
    BUILD.mkdir(exist_ok=True)
    cached = BUILD / f"kernels-{key}.ptx"
    if cached.exists():
        return cached.read_bytes()
    prog = _check(nvrtc.nvrtcCreateProgram(source.encode(), b"kernels.cu", 0, [], []))
    opts = [o.encode() for o in options]
    result = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    log_size = _check(nvrtc.nvrtcGetProgramLogSize(prog))
    log = b" " * log_size
    nvrtc.nvrtcGetProgramLog(prog, log)
    if result[0] != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        raise RuntimeError("NVRTC compile failed:\n" + log.decode(errors="replace"))
    size = _check(nvrtc.nvrtcGetPTXSize(prog))
    ptx = b" " * size
    _check(nvrtc.nvrtcGetPTX(prog, ptx))
    cached.write_bytes(ptx)
    return ptx


class Module:
    """One loaded module (its own __constant__ parameter block)."""

    def __init__(self, ptx: bytes):
        torch.cuda.init()
        torch.zeros(1, device="cuda")          # make sure the primary context is current
        _check(driver.cuInit(0))
        self.module = _check(driver.cuModuleLoadData(ptx))
        self.functions = {}

    def function(self, name):
        if name not in self.functions:
            self.functions[name] = _check(driver.cuModuleGetFunction(self.module, name.encode()))
        return self.functions[name]

    def set_global(self, name, struct):
        ptr, size = _check(driver.cuModuleGetGlobal(self.module, name.encode()))
        if size != ctypes.sizeof(struct):
            raise RuntimeError(f"{name}: device size {size} != host size {ctypes.sizeof(struct)}")
        _check(driver.cuMemcpyHtoD(ptr, ctypes.addressof(struct), size))

    def launch(self, name, grid, block, *args, shared=0):
        """args: python ints (int32) or tensors (device pointers)."""
        f = self.function(name)
        stream = torch.cuda.current_stream().cuda_stream
        values = tuple(a.data_ptr() if isinstance(a, torch.Tensor) else a for a in args)
        types = tuple(ctypes.c_void_p if isinstance(a, torch.Tensor) else ctypes.c_int for a in args)
        params = (values, types) if args else 0
        _check(driver.cuLaunchKernel(f, grid, 1, 1, block, 1, 1, shared, stream, params, 0))

    def memset32(self, tensor, value=0):
        stream = torch.cuda.current_stream().cuda_stream
        _check(driver.cuMemsetD32Async(tensor.data_ptr(), value, tensor.numel(), stream))


def function_attributes(module: Module, name: str) -> dict:
    """Registers, spills (local bytes) and static shared memory of a kernel (for tuning)."""
    f = module.function(name)
    attr = driver.CUfunction_attribute
    return {
        "registers": _check(driver.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_NUM_REGS, f)),
        "local_bytes": _check(driver.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f)),
        "shared_bytes": _check(driver.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, f)),
        "max_threads": _check(driver.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, f)),
    }
