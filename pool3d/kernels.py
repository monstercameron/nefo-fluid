"""Loader for pool3d/kernels.cu: NVRTC -> PTX (compiled at startup, not cached), loaded with engine/runtime.py's Module
(imported read-only), launched on torch's current stream with typed arguments."""

import ctypes
from pathlib import Path
import sys

import torch
from cuda.bindings import driver, nvrtc

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "engine"))

from engine import ARCH  # noqa: E402
from runtime import Module, _check, _include_dir  # noqa: E402


class Fam(ctypes.Structure):
    _fields_ = (
        [(n, ctypes.c_int) for n in ("S n maxn in_idx fixed_idx gcols grows ncols M first cross ogrows ogcols oS oncols "
                                     "ipad").split()]
        + [(n, ctypes.c_float) for n in ("s origin band cell colw width contact shell pmass friction xsph alpha beta kappa "
                                         "oorigin oband ocolw oextent reach hbias").split()]
        + [(n, ctypes.c_uint64) for n in ("px pv ppv pnb pnbcnt ppres planes pos_out comp_out speed_out gsum gcnt ccnt "
                                          "ogsum ogcnt occnt ocol").split()]
    )


def compile_module():
    source = (HERE / "kernels.cu").read_text()
    options = [f"--gpu-architecture={ARCH}", "--std=c++17", f"-I{_include_dir()}", "--use_fast_math"]
    prog = _check(nvrtc.nvrtcCreateProgram(source.encode(), b"pool3d_kernels.cu", 0, [], []))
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
    return Module(ptx)


class Pointer(int):
    """A raw device address argument."""


def launch(module, name, threads, *args, block=256):
    """args: tensors (device pointers), Pointer(address) or python ints (int32)."""
    f = module.function(name)
    stream = torch.cuda.current_stream().cuda_stream
    values = tuple(a.data_ptr() if isinstance(a, torch.Tensor) else int(a) for a in args)
    types = tuple(ctypes.c_void_p if isinstance(a, (torch.Tensor, Pointer)) else ctypes.c_int for a in args)
    grid = max(1, (threads + block - 1) // block)
    _check(driver.cuLaunchKernel(f, grid, 1, 1, block, 1, 1, 0, stream, (values, types), 0))
