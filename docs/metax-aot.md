# MetaX Triton AOT

NineToothed can use MetaX Triton with the MACA CUDA bridge to export C++ launchers.
Set the compiler path explicitly, for example:

```sh
export NINETOOTHED_CUDA_COMPILER=/opt/maca/tools/cu-bridge/bin/nvcc
```

Some vendor Triton builds report the `maca` target but ship AOT launcher templates
only for `cuda` and `hip`. NineToothed stages the installed compiler and its CUDA
driver templates in a temporary directory for this case. The device target,
binary format and warp size continue to come from MetaX Triton. Neither the
installed Triton package nor the CUDA/NVIDIA path is rewritten.

Standalone C++ callers must initialize the MACA Runtime (for example,
`cudaSetDevice(device_index)` through cu-bridge) before launching. On MACA 3.9,
`cuDevicePrimaryCtxRetain` and `cuCtxSetCurrent` alone can succeed while
`cuCtxGetCurrent` still reports a null context. NineToothed intentionally retains
its context validation; it does not launch against a null context. Applications
that already initialize the device through the Runtime, including InfiniLM,
satisfy this requirement.

Validated on C500 with PyTorch `2.10.0+metax3.9.0.8` and vendor Triton `3.6.0`.
This is compiler plumbing; it does not by itself establish model speedups.
