"""Invoke Triton's AOT compiler with isolated MetaX CUDA-bridge templates.

Some MetaX Triton distributions compile device code but ship launcher templates
only for cuda/hip. MetaX's cu-bridge provides the CUDA driver interface. Reuse
the installed CUDA templates in a temporary compiler tree; preserve the actual
MetaX compiler target and warp size, and never modify the installed package.
"""

import argparse
import os
import runpy
import shutil
import tempfile
from pathlib import Path


def prepare_compiler(compiler_path: Path, backend: str, staging: Path) -> Path:
    """Return the upstream compiler or an isolated tree with bridge templates."""
    templates = compiler_path.parent / "extra"
    if backend != "maca" or (templates / backend).is_dir():
        return compiler_path

    cuda_templates = templates / "cuda"
    if not all((cuda_templates / name).is_file() for name in ("compile.c", "compile.h")):
        raise RuntimeError("MetaX AOT requires Triton's CUDA-bridge C/H launcher templates")

    staged_compiler = staging / "compile.py"
    shutil.copy2(compiler_path, staged_compiler)
    shutil.copytree(cuda_templates, staging / "extra" / backend)
    return staged_compiler


def main():
    """Preserve Triton's CLI and vendor target when staging missing templates."""
    import triton
    if os.environ.get("NINETOOTHED_TRITON_TARGET") == "cuda:71:64":
        # CoreX 5.0's legacy CLI imports an absent nvidia.driver and assumes
        # 32-lane warps. Stage its own templates without changing site-packages.
        tools = Path(triton.__file__).parent / "tools"
        with tempfile.TemporaryDirectory(prefix="ninetoothed-ivcore11-") as directory:
            staged = Path(directory) / "compile.py"
            script = (tools / "compile.py").read_text()
            script = script.replace("triton.backends.nvidia.driver", "triton.backends.iluvatar.driver")
            # CoreX 5's AttrsDescriptor only recognizes 4-byte divisibility.
            # Keep the stronger :16 runtime predicate for pointer dispatch.
            script = script.replace(
                "AttrsDescriptor.from_hints(hints)",
                "AttrsDescriptor.from_hints({i: 4 if v == 16 else v for i, v in hints.items()})",
            )
            call = "triton.compile(src, options=opts)"
            # CoreX's kernel_suffix references the retired divisibility_16
            # attribute. Its linker uses d for :16 in the runtime argument list.
            script = script.replace(
                "kernel_suffix(signature.values(), attrs)",
                """''.join(str(i) + ("d" if hints.get(kernel.arg_names.index(arg)) == 16 else "")
                        for i, arg in enumerate(arg_names))""",
            )
            script = script.replace('"triton_kernel_name": args.kernel_name', '"triton_kernel_name": ccinfo.metadata.name')
            if call not in script:
                raise RuntimeError("Expected the CoreX 5.0 Triton AOT CLI")
            staged.write_text(script.replace(call, 'triton.compile(src, options=opts, target=triton.backends.compiler.GPUTarget("cuda", 71, 64))'))
            template = (tools / "compile.c").read_text()
            if "{num_warps} * 32" not in template:
                raise RuntimeError("Unexpected CoreX AOT launch template")
            template = template.replace("{num_warps} * 32", "{num_warps} * 64")
            template = template.replace("#include <stdio.h>", "#include <stdio.h>\n#include <stdlib.h>")
            template = template.replace("int dev = 0;", "CUdevice dev; CUDA_CHECK(cuCtxGetDevice(&dev));")
            template = template.replace("if(gX * gY * gZ > 0)",
                                        "if (!gX || !gY || !gZ) return CUDA_SUCCESS;")
            (Path(directory) / "compile.c").write_text(template)
            shutil.copy2(tools / "compile.h", directory)
            runpy.run_path(str(staged), run_name="__main__")
        return

    import triton.tools.compile as compiler

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--target", "-t")
    args, _ = parser.parse_known_args()
    backend = (
        args.target.split(":", 1)[0]
        if args.target
        else triton.runtime.driver.active.get_current_target().backend
    )
    with tempfile.TemporaryDirectory(prefix="ninetoothed-triton-aot-") as directory:
        path = prepare_compiler(Path(compiler.__file__), backend, Path(directory))
        runpy.run_path(str(path), run_name="__main__")


if __name__ == "__main__":
    main()
